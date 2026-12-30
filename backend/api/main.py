import sys
import os
import io
import json
import asyncio
import base64
import hashlib
import threading
from datetime import datetime
from typing import Any, Dict, Optional
import numpy as np
import torch
import cv2
from PIL import Image
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.concurrency import run_in_threadpool

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.image_validator import validate_image
from utils.predictor import OcuScanPredictor, parse_blood_pressure
from segmentation import VesselSegmentor, OpticDiscSegmentor, LesionDetector, RetinalPreprocessor
from morphometrics import (TortuosityAnalyzer, FractalAnalyzer, BifurcationAnalyzer,
                           VesselCalibreAnalyzer, camera_fov_degrees)
from analysis.pipeline import EyePipeline
from diagnosis.dr_grader import DiabeticRetinopathyGrader
from diagnosis.glaucoma_assessor import GlaucomaAssessor
from diagnosis.hypertensive_grader import HypertensiveRetinopathyGrader
from api.jobs import JobQueue, Progress, AnalysisError, QueueFull
from database import init_db, save_diagnostic_report, get_all_reports, get_report_by_id, delete_report, get_clinical_stats

INTENDED_USE = ("Research prototype for retinal image analysis. Not a medical device: not cleared or "
                "approved by the FDA or any regulator, and not for diagnosis or treatment decisions.")

app = FastAPI(
    title="OcuScan Clinical Diagnostic API",
    description="Multimodal Retinal Diagnostic Engine for Ophthalmic & Systemic Triage",
    version="2.0.0"
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize models and analyzers once on startup
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "model", "ocuscan_best.pth")

def _check_weight_files(model_dir: str) -> None:
    """The .pth files are stored with Git LFS. A clone made without Git LFS
    has small text pointer files instead; fail with a clear message rather
    than a cryptic unpickling error (or a silent fallback to classical methods)."""
    import glob
    for path in glob.glob(os.path.join(model_dir, "*.pth")):
        with open(path, "rb") as f:
            if f.read(40).startswith(b"version https://git-lfs"):
                raise RuntimeError(
                    f"{path} is a Git LFS pointer, not the model weights. Install Git LFS "
                    "(https://git-lfs.com), then run `git lfs install` and `git lfs pull` in the repository.")


_check_weight_files(os.path.join(BASE_DIR, "model"))
print("[STARTUP] Loading OcuScan AI & Clinical Engines...")
predictor = OcuScanPredictor(MODEL_PATH)
# Trained segmentation weights are used when present in model/ (see
# tools/train_vessel_unet.py and tools/train_disc_cup.py); otherwise the
# classical methods run, and /health and every report say which.
VESSEL_MODEL = os.path.join(BASE_DIR, "model", "vessel_unet.pth")
DISC_MODEL = os.path.join(BASE_DIR, "model", "disc_cup_unet.pth")
vessel_segmentor = VesselSegmentor(VESSEL_MODEL)
optic_disc_segmentor = OpticDiscSegmentor(DISC_MODEL)
lesion_detector = LesionDetector()
tortuosity_analyzer = TortuosityAnalyzer()
fractal_analyzer = FractalAnalyzer()
bifurcation_analyzer = BifurcationAnalyzer()
dr_grader = DiabeticRetinopathyGrader()
glaucoma_assessor = GlaucomaAssessor()
hypertensive_grader = HypertensiveRetinopathyGrader()
calibre_analyzer = VesselCalibreAnalyzer()
eye_pipeline = EyePipeline(vessel_segmentor, optic_disc_segmentor, lesion_detector, tortuosity_analyzer,
                           fractal_analyzer, bifurcation_analyzer, calibre_analyzer, dr_grader,
                           glaucoma_assessor, hypertensive_grader)
init_db()
print("[STARTUP] All engines & database initialized successfully!")


@app.get("/")
def root():
    return {
        "service": "OcuScan Clinical Workstation API",
        "version": "2.0.0",
        "status": "online",
        "intended_use": INTENDED_USE,
        "capabilities": [
            "10-year cardiovascular risk (WHO 2019 model) and kidney disease screen (SCORED), with the dual-eye network's research output shown separately (uncalibrated)",
            "Diabetic retinopathy grading on the International Clinical DR scale (ICDR 0-4) from detected lesions",
            "Glaucoma suspect flag from vertical cup-to-disc ratio and ISNT rule",
            "Hypertensive retinopathy signs: measured artery/vein ratio and lesion pattern (partial Keith-Wagener-Barker)",
            "Vessel & Optic Disc Segmentation",
            "Multi-Lesion Detection (MAs, HEs, EXs, CWS)",
            "Vascular Morphometrics (Fractal Df, Tortuosity, Bifurcation)"
        ]
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "deep_learning_backbone": f"{predictor.model_name} dual-eye ({predictor.img_size}px), metrics unverified",
        "vessel_segmentation": vessel_segmentor.model_info,
        "optic_disc_segmentation": optic_disc_segmentor.model_info,
        "lesion_detection": {"method": "classical"},
        "vessel_calibre": {"method": "classical (FWHM widths, 2-means artery/vein, revised Knudtson)"},
        "diagnostics_ready": True,
        "scan_workers": scan_queue.workers,
        "scans_in_progress": scan_queue.active,
        "intended_use": INTENDED_USE,
    }


def _cpu_threads_per_scan() -> int:
    return max(1, (os.cpu_count() or 2) // scan_queue.workers)


scan_queue = JobQueue()
torch.set_num_threads(_cpu_threads_per_scan())
# GradCAM registers hooks on the shared network, so systemic predictions run one at a time.
_predictor_lock = threading.Lock()

# SHA-256 of the bundled sample photos: a scan of these is a demo, wherever it came from.
with open(os.path.join(BASE_DIR, "database", "demo_images.json")) as _f:
    DEMO_IMAGE_HASHES = set(json.load(_f)["sha256"].values())


@app.post("/validate-image")
async def validate(file: UploadFile = File(...)):
    image_bytes = await file.read()
    # Off the event loop, on the general thread pool (not behind queued scans).
    result = await run_in_threadpool(validate_image, image_bytes)
    return JSONResponse(content=result)


async def _read_scan_request(left_eye: UploadFile, right_eye: UploadFile, fields: Dict[str, Any]) -> Dict[str, Any]:
    return {"left_bytes": await left_eye.read(), "right_bytes": await right_eye.read(), **fields}


def analyse_scan(req: Dict[str, Any], progress: Optional[Progress] = None) -> Dict[str, Any]:
    """
    Full bilateral analysis, run on a scan worker thread. Raises AnalysisError
    for scans that cannot be analysed. ``progress`` records real stages.
    """
    left_bytes, right_bytes = req["left_bytes"], req["right_bytes"]

    def step(key):
        if progress:
            progress.step(key)

    eye_cb = progress.eye_callback() if progress else None

    # 1. Server-side quality check: invalid images never get analysed,
    #    whatever the client did.
    step("quality")
    for side, data in (("Left", left_bytes), ("Right", right_bytes)):
        val = validate_image(data)
        if not val.get("valid", False):
            raise AnalysisError(422, f"{side} Eye: {val.get('reason', 'Image rejected during clinical pre-screening')}")

    # 2. Full analysis of both eyes
    sbp, dbp = parse_blood_pressure(req.get("blood_pressure"))
    patient = {"diabetes": req["diabetes"], "diabetes_type": req["diabetes_type"], "systolic": sbp, "diastolic": dbp}
    try:
        step("left")
        left_res = eye_pipeline.analyse_eye(left_bytes, "left", patient, progress=eye_cb)
        step("right")
        right_res = eye_pipeline.analyse_eye(right_bytes, "right", patient, progress=eye_cb)
    except ValueError as decode_err:
        raise AnalysisError(422, str(decode_err))
    combined = eye_pipeline.combine(left_res, right_res, patient)

    dr_res = combined["diabetic_retinopathy"]
    glaucoma_res = combined["glaucoma"]
    htn_res = combined["hypertensive_retinopathy"]

    # 3. Systemic risk: rule-based risk-factor burden (shown as the score)
    #    plus the neural network's raw, uncalibrated output and GradCAM
    #    heatmaps for both eyes computed on the patient's real inputs.
    step("systemic")
    with _predictor_lock:
        ai_res = predictor.predict(left_bytes, right_bytes, req["age"], req["gender"], req.get("blood_pressure"),
                                   req["diabetes"], req["smoking"], req["family_history"], req.get("height"),
                                   req.get("weight"), dr_res.get("dr_grade"),
                                   cholesterol=req.get("cholesterol"),
                                   hypertension_diagnosed=req.get("hypertension_diagnosed"),
                                   cvd_history=req.get("cvd_history"), heart_failure=req.get("heart_failure"),
                                   leg_circulation=req.get("leg_circulation"), anaemia=req.get("anaemia"),
                                   proteinuria=req.get("proteinuria"), alcohol=req.get("alcohol"))

    # 4. Overall triage: highest numeric urgency across specialties and eyes
    #    (0 routine, 1 monitor/review, 2 refer, 3 urgent, 4 emergency).
    #    A high risk-factor burden calls for a risk assessment (refer); the
    #    uncalibrated network output never drives triage.
    step("report")
    # WHO 10-year CVD risk of 20% or more (or known CVD) calls for risk
    # management (refer); 10-20% for review. A positive SCORED screen calls
    # for a kidney function blood test (review).
    heart_lbl = ai_res["heart_risk"].get("label")
    systemic_level = max(2 if heart_lbl == "HIGH" else 1 if heart_lbl == "MEDIUM" else 0,
                         1 if ai_res["kidney_risk"].get("positive") else 0)
    level = max(dr_res.get("urgency_level", 0), glaucoma_res.get("urgency_level", 0),
                htn_res.get("urgency_level", 0), systemic_level)
    overall_triage, triage_badge = {
        4: ("CRITICAL / EMERGENCY ACTION", "CRITICAL"),
        3: ("PRIORITY CLINICAL EVALUATION", "HIGH PRIORITY"),
        2: ("SPECIALIST REFERRAL RECOMMENDED", "MODERATE"),
        1: ("MONITORING / IMAGE REVIEW RECOMMENDED", "MODERATE"),
        0: ("ROUTINE ANNUAL SCREENING", "NORMAL"),
    }[level]

    def layers(res, suffix):
        return {f"{k}{suffix}": v for k, v in res["_layers"].items()}

    per_eye = {side: {k: v for k, v in res.items() if k != "_layers"}
               for side, res in (("left", left_res), ("right", right_res))}

    hashes = {"left": hashlib.sha256(left_bytes).hexdigest(), "right": hashlib.sha256(right_bytes).hexdigest()}
    is_demo = bool(req.get("is_demo")) or bool(set(hashes.values()) & DEMO_IMAGE_HASHES)
    diabetes = req["diabetes"]

    payload = {
        "triage_summary": {
            "overall_status": overall_triage,
            "badge": triage_badge,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        },
        "systemic_risk": {
            "heart_risk": {k: v for k, v in ai_res["heart_risk"].items() if not k.startswith("gradcam")},
            "kidney_risk": {k: v for k, v in ai_res["kidney_risk"].items() if not k.startswith("gradcam")},
            "model_info": ai_res["model_info"]
        },
        # Patient level = worse eye; each eye's own result is under per_eye
        "ophthalmic_diagnoses": {
            "diabetic_retinopathy": dr_res,
            "glaucoma": glaucoma_res,
            "hypertensive_retinopathy": htn_res
        },
        "per_eye": per_eye,
        "lesion_breakdown": combined["lesion_breakdown"],
        "biomarkers": combined["biomarkers"],
        "analysis_warnings": combined["warnings"],
        "engines": {
            "vessel_segmentation": vessel_segmentor.model_info["method"],
            "optic_disc_segmentation": optic_disc_segmentor.model_info["method"],
            "lesion_detection": "classical",
            "vessel_calibre": "classical",
        },
        "scale": {
            "basis": f"{camera_fov_degrees():g}-degree camera field at ~288 µm of retina per degree (approximate)",
            "um_per_px_left": left_res["measurements"]["um_per_px"],
            "um_per_px_right": right_res["measurements"]["um_per_px"],
        },
        "visual_layers": {
            **layers(left_res, ""),
            **layers(right_res, "_right"),
            # Heatmaps for both eyes; each uses the other eye and the real age/sex
            "gradcam_heart": f"data:image/png;base64,{ai_res['heart_risk'].get('gradcam')}",
            "gradcam_kidney": f"data:image/png;base64,{ai_res['kidney_risk'].get('gradcam')}",
            "gradcam_heart_right": f"data:image/png;base64,{ai_res['heart_risk'].get('gradcam_right')}",
            "gradcam_kidney_right": f"data:image/png;base64,{ai_res['kidney_risk'].get('gradcam_right')}",
        },
        "intended_use": INTENDED_USE,
        "metadata": {
            "age": req["age"],
            "gender": req["gender"],
            "smoking": req["smoking"],
            "alcohol": req["alcohol"],
            "family_history": req["family_history"],
            "diabetes": diabetes,
            "height": req.get("height"),
            "weight": req.get("weight"),
            "blood_pressure": req.get("blood_pressure"),
            "diabetes_type": req["diabetes_type"] if diabetes else None,
            "patientId": req.get("patient_id"),
            "analysed_eyes": ["left", "right"],
            "is_demo": is_demo,
            "image_sha256": hashes,
            "cholesterol_mg_dl": req.get("cholesterol"),
            "history": {k: req.get(k) for k in ("hypertension_diagnosed", "cvd_history", "heart_failure",
                                                 "leg_circulation", "anaemia", "proteinuria")},
        }
    }

    # Persist report in clinical database
    try:
        report_id = save_diagnostic_report(payload)
        payload["metadata"]["report_id"] = report_id
    except Exception as db_err:
        print(f"[DATABASE WARNING] Failed to persist report: {db_err}")
    return payload


def _busy(e: QueueFull) -> JSONResponse:
    return JSONResponse(status_code=503, headers={"Retry-After": "10"},
                        content={"error": f"Server busy: {e}"})


def _tri(value: Optional[str]) -> Optional[bool]:
    """Yes / no / not known form answer."""
    if value is None:
        return None
    v = str(value).strip().lower()
    if v in ("yes", "true", "1"):
        return True
    if v in ("no", "false", "0"):
        return False
    return None


def _scan_fields(age, gender, smoking, alcohol, family_history, diabetes, height, weight,
                 blood_pressure, diabetes_type, patient_id, is_demo, cholesterol=None,
                 hypertension_diagnosed=None, cvd_history=None, heart_failure=None,
                 leg_circulation=None, anaemia=None, proteinuria=None) -> Dict[str, Any]:
    if cholesterol is not None and not 50 <= cholesterol <= 500:
        raise AnalysisError(422, "Total cholesterol must be in mg/dL (50 to 500).")
    return {"age": age, "gender": gender, "smoking": smoking, "alcohol": alcohol,
            "family_history": family_history, "diabetes": diabetes, "height": height, "weight": weight,
            "blood_pressure": blood_pressure, "diabetes_type": diabetes_type, "patient_id": patient_id,
            "is_demo": is_demo, "cholesterol": cholesterol,
            "hypertension_diagnosed": _tri(hypertension_diagnosed), "cvd_history": _tri(cvd_history),
            "heart_failure": _tri(heart_failure), "leg_circulation": _tri(leg_circulation),
            "anaemia": _tri(anaemia), "proteinuria": _tri(proteinuria)}


@app.post("/predict")
async def predict(
    left_eye: UploadFile = File(...),
    right_eye: UploadFile = File(...),
    age: int = Form(...),
    gender: str = Form(...),
    smoking: str = Form("never"),
    alcohol: str = Form("never"),
    family_history: bool = Form(False),
    diabetes: bool = Form(False),
    height: float = Form(None),
    weight: float = Form(None),
    blood_pressure: str = Form(None),
    diabetes_type: str = Form("unknown"),
    patient_id: str = Form(None),
    is_demo: bool = Form(False),
    cholesterol: float = Form(None),
    hypertension_diagnosed: str = Form(None),
    cvd_history: str = Form(None),
    heart_failure: str = Form(None),
    leg_circulation: str = Form(None),
    anaemia: str = Form(None),
    proteinuria: str = Form(None),
):
    """Analyse a scan and wait for the result. For progress, use POST /analyses."""
    try:
        req = await _read_scan_request(left_eye, right_eye, _scan_fields(
            age, gender, smoking, alcohol, family_history, diabetes, height, weight,
            blood_pressure, diabetes_type, patient_id, is_demo, cholesterol, hypertension_diagnosed,
            cvd_history, heart_failure, leg_circulation, anaemia, proteinuria))
    except AnalysisError as e:
        return JSONResponse(status_code=e.status, content={"error": e.message})
    try:
        fut = scan_queue.run(lambda: analyse_scan(req))
    except QueueFull as e:
        return _busy(e)
    try:
        return JSONResponse(content=await asyncio.wrap_future(fut))
    except AnalysisError as e:
        return JSONResponse(status_code=e.status, content={"error": e.message})
    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": f"Internal Diagnostic Pipeline Error: {str(e)}"})


@app.post("/analyses", status_code=202)
async def start_analysis(
    left_eye: UploadFile = File(...),
    right_eye: UploadFile = File(...),
    age: int = Form(...),
    gender: str = Form(...),
    smoking: str = Form("never"),
    alcohol: str = Form("never"),
    family_history: bool = Form(False),
    diabetes: bool = Form(False),
    height: float = Form(None),
    weight: float = Form(None),
    blood_pressure: str = Form(None),
    diabetes_type: str = Form("unknown"),
    patient_id: str = Form(None),
    is_demo: bool = Form(False),
    cholesterol: float = Form(None),
    hypertension_diagnosed: str = Form(None),
    cvd_history: str = Form(None),
    heart_failure: str = Form(None),
    leg_circulation: str = Form(None),
    anaemia: str = Form(None),
    proteinuria: str = Form(None),
):
    """Queue a scan; poll GET /analyses/{job_id} for real progress and the result."""
    try:
        req = await _read_scan_request(left_eye, right_eye, _scan_fields(
            age, gender, smoking, alcohol, family_history, diabetes, height, weight,
            blood_pressure, diabetes_type, patient_id, is_demo, cholesterol, hypertension_diagnosed,
            cvd_history, heart_failure, leg_circulation, anaemia, proteinuria))
    except AnalysisError as e:
        return JSONResponse(status_code=e.status, content={"error": e.message})
    try:
        job_id = scan_queue.submit(lambda progress: analyse_scan(req, progress))
    except QueueFull as e:
        return _busy(e)
    return JSONResponse(status_code=202, content={"job_id": job_id, "status_url": f"/analyses/{job_id}"})


@app.get("/analyses/{job_id}")
def analysis_status(job_id: str):
    status = scan_queue.get(job_id)
    if status is None:
        return JSONResponse(status_code=404, content={"error": "Unknown or expired analysis job. Start the scan again."})
    return status


@app.get("/api/reports")
def list_reports(q: str = None, include_demo: bool = False):
    """Retrieve list of patient diagnostic reports from SQLite (demo records only on request)."""
    try:
        reports = get_all_reports(search_query=q, include_demo=include_demo)
        return {"reports": reports, "count": len(reports)}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/api/reports/{report_id}")
def get_report(report_id: int):
    """Retrieve full diagnostic JSON for a single report."""
    try:
        report = get_report_by_id(report_id)
        if not report:
            return JSONResponse(status_code=404, content={"error": "Report not found"})
        return report
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.delete("/api/reports/{report_id}")
def remove_report(report_id: int):
    """Delete a screening report."""
    try:
        success = delete_report(report_id)
        if not success:
            return JSONResponse(status_code=404, content={"error": "Report not found"})
        return {"success": True, "message": f"Report {report_id} deleted"}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/api/stats")
def stats(include_demo: bool = False):
    """Aggregate screening statistics; demo records are excluded unless include_demo."""
    try:
        return get_clinical_stats(include_demo=include_demo)
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})