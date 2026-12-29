"""
Bounded worker pool and progress tracking for scan analyses.

Image analysis is CPU-heavy (seconds per scan). It never runs on the event
loop: every scan goes to a fixed-size pool of worker threads, so the server
keeps answering other requests (health checks, history, status polls) while
scans run. The pool size caps how many scans use the CPU at once; further
scans wait in a queue, and when the queue is full new scans are refused with
HTTP 503 rather than piling up.

Each queued scan is a *job* with real progress: the pipeline reports each
stage as it starts, and GET /analyses/{job_id} returns those stages.
"""
from __future__ import annotations

import os
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Tuple

from analysis.pipeline import PIPELINE_STAGES

EYE_STAGE_LABELS = {
    "preprocess": "preparing image",
    "vessels": "segmenting vessels",
    "optic_disc": "optic disc and cup",
    "lesions": "lesion detection",
    "morphometrics": "vessel shape measurements",
    "calibre": "artery/vein calibre",
    "grading": "grading",
}

# Job-level steps shown to the user. Each eye step is made of PIPELINE_STAGES.
JOB_STEPS: List[Tuple[str, str]] = [
    ("quality", "Image quality checks (both eyes)"),
    ("left", "Left eye: vessels, optic disc, lesions, measurements"),
    ("right", "Right eye: vessels, optic disc, lesions, measurements"),
    ("systemic", "Risk-factor score and AI heatmaps"),
    ("report", "Combining both eyes and saving the report"),
]
_UNITS = {"quality": 1, "left": len(PIPELINE_STAGES), "right": len(PIPELINE_STAGES), "systemic": 1, "report": 1}
TOTAL_UNITS = sum(_UNITS.values())


class AnalysisError(Exception):
    """A scan that cannot be analysed (bad image etc.); carries an HTTP status."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


class QueueFull(Exception):
    pass


def _env_int(name: str, default: int) -> int:
    try:
        return max(1, int(os.environ.get(name, default)))
    except ValueError:
        return default


class Progress:
    """Records which step and sub-stage a job is in. Thread-safe."""

    def __init__(self, job: "Job"):
        self._job = job

    def step(self, key: str) -> None:
        with self._job.lock:
            self._job.finish_current_step()
            self._job.step = key
            self._job.stage = None

    def stage(self, eye_stage: str) -> None:
        with self._job.lock:
            if self._job.stage is not None:
                self._job.units_done += 1
            self._job.stage = eye_stage

    def eye_callback(self) -> Callable[[str], None]:
        return self.stage


class Job:
    def __init__(self, job_id: str):
        self.id = job_id
        self.lock = threading.Lock()
        self.status = "queued"
        self.step: Optional[str] = None
        self.stage: Optional[str] = None
        self.done_steps: List[str] = []
        self.units_done = 0
        self.result: Optional[Dict[str, Any]] = None
        self.error: Optional[Dict[str, Any]] = None
        self.created = time.time()
        self.finished: Optional[float] = None

    def finish_current_step(self) -> None:
        if self.step and self.step not in self.done_steps:
            self.done_steps.append(self.step)
            self.units_done = sum(_UNITS[s] for s in self.done_steps)

    def public(self, queue_position: Optional[int]) -> Dict[str, Any]:
        with self.lock:
            steps = []
            for key, label in JOB_STEPS:
                if key in self.done_steps:
                    st = "done"
                elif key == self.step and self.status == "running":
                    st = "running"
                elif key == self.step and self.status == "failed":
                    st = "failed"
                else:
                    st = "pending"
                steps.append({"key": key, "label": label, "status": st})
            detail = None
            if self.status == "running" and self.step in ("left", "right") and self.stage:
                detail = f"{self.step.capitalize()} eye: {EYE_STAGE_LABELS.get(self.stage, self.stage)}"
            out = {
                "job_id": self.id,
                "status": self.status,
                "steps": steps,
                "current_step": self.step if self.status == "running" else None,
                "detail": detail,
                "progress": round(min(self.units_done, TOTAL_UNITS) / TOTAL_UNITS, 3),
                "queue_position": queue_position,
            }
            if self.status == "done":
                out["result"] = self.result
            if self.status == "failed":
                out["error"] = self.error
            return out


class JobQueue:
    """
    Fixed pool of scan workers.

    OCUSCAN_SCAN_WORKERS (default 2) scans run at once; up to
    OCUSCAN_MAX_PENDING_SCANS (default 16) may be queued or running in total.
    Finished jobs are kept for OCUSCAN_JOB_TTL_SECONDS (default 900).
    """

    def __init__(self, workers: Optional[int] = None, max_pending: Optional[int] = None,
                 ttl_seconds: Optional[int] = None):
        self.workers = workers or _env_int("OCUSCAN_SCAN_WORKERS", 2)
        self.max_pending = max_pending or _env_int("OCUSCAN_MAX_PENDING_SCANS", 16)
        self.ttl = ttl_seconds or _env_int("OCUSCAN_JOB_TTL_SECONDS", 900)
        self._executor = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="ocuscan-scan")
        self._lock = threading.Lock()
        self._jobs: Dict[str, Job] = {}
        self._order: List[str] = []  # job ids in submission order
        self._active = 0  # queued + running, including synchronous /predict calls

    # -- capacity -------------------------------------------------------------
    def _reserve(self) -> None:
        with self._lock:
            self._expire()
            if self._active >= self.max_pending:
                raise QueueFull(f"{self._active} scans are already queued or running; try again shortly.")
            self._active += 1

    def _release(self) -> None:
        with self._lock:
            self._active -= 1

    def _expire(self) -> None:
        now = time.time()
        for jid in [j for j, job in self._jobs.items() if job.finished and now - job.finished > self.ttl]:
            del self._jobs[jid]
            self._order.remove(jid)

    @property
    def active(self) -> int:
        with self._lock:
            return self._active

    # -- jobs -----------------------------------------------------------------
    def submit(self, fn: Callable[[Progress], Dict[str, Any]]) -> str:
        """Queue ``fn(progress)``; returns a job id. Raises QueueFull."""
        self._reserve()
        job = Job(uuid.uuid4().hex)
        with self._lock:
            self._jobs[job.id] = job
            self._order.append(job.id)
        self._executor.submit(self._run_job, job, fn)
        return job.id

    def _run_job(self, job: Job, fn: Callable[[Progress], Dict[str, Any]]) -> None:
        with job.lock:
            job.status = "running"
        progress = Progress(job)
        try:
            result = fn(progress)
            with job.lock:
                job.finish_current_step()
                job.units_done = TOTAL_UNITS
                job.result = result
                job.status = "done"
        except AnalysisError as e:
            with job.lock:
                job.status = "failed"
                job.error = {"status": e.status, "message": e.message}
        except Exception as e:  # pragma: no cover - logged and reported
            import traceback
            traceback.print_exc()
            with job.lock:
                job.status = "failed"
                job.error = {"status": 500, "message": f"Internal Diagnostic Pipeline Error: {e}"}
        finally:
            with job.lock:
                job.finished = time.time()
            self._release()

    def get(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            self._expire()
            job = self._jobs.get(job_id)
            if job is None:
                return None
            queued = [j for j in self._order if self._jobs[j].status == "queued"]
        pos = queued.index(job_id) + 1 if job_id in queued else None
        return job.public(pos)

    def run(self, fn: Callable[[], Any]) -> Future:
        """Run ``fn`` on the scan pool (for the synchronous /predict). Raises QueueFull."""
        self._reserve()
        fut = self._executor.submit(fn)
        fut.add_done_callback(lambda _f: self._release())
        return fut
