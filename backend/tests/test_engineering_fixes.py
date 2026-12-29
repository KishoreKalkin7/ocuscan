"""
Regression tests for the engineering fixes:
 21. scans never block the server; bounded worker pool; real progress
 23. demo cases are flagged and kept out of the statistics
 24. pinned dependencies; clear error for Git LFS pointer files
 25. no unsupported claims (FDA, DICOM, HIPAA, ETDRS); research-use statement
"""
import glob
import hashlib
import json
import os
import re
import sqlite3
import threading
import time

import cv2
import numpy as np
import pytest

BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(BACKEND)
SAMPLES = os.path.join(REPO, "frontend", "ocuscan-app", "public", "samples")
FRONTEND_SRC = os.path.join(REPO, "frontend", "ocuscan-app", "src")

FORM = dict(age="60", gender="male", smoking="never", alcohol="never", diabetes="true",
            diabetes_type="type2", family_history="false", blood_pressure="130/80")


def read(name):
    with open(os.path.join(SAMPLES, name), "rb") as f:
        return f.read()


def reencoded(name):
    """Same photo, different bytes: not recognisable as a bundled sample."""
    img = cv2.imdecode(np.frombuffer(read(name), np.uint8), cv2.IMREAD_COLOR)
    return cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes()


def files(left, right):
    return {"left_eye": ("l.png", left, "image/png"), "right_eye": ("r.png", right, "image/png")}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import database.db as db
    db.DB_FILE = str(tmp_path_factory.mktemp("db") / "eng.db")
    db.init_db()
    from fastapi.testclient import TestClient
    import api.main as main
    return TestClient(main.app)


def _wait(client, job_id, timeout=180):
    seen = []
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = client.get(f"/analyses/{job_id}").json()
        seen.append(st)
        if st["status"] in ("done", "failed"):
            return st, seen
        time.sleep(0.05)
    raise AssertionError("analysis did not finish")


# ---------------------------------------------------------------- item 21
def test_server_answers_while_a_scan_runs(client):
    """The old async endpoint ran the analysis on the event loop, so every
    other request waited for it. Health checks must stay fast mid-scan."""
    r = client.post("/analyses", data=FORM, files=files(reencoded("sample_dr_left.png"),
                                                        reencoded("sample_dr_right.png")))
    assert r.status_code == 202
    job = r.json()["job_id"]
    latencies = []
    while client.get(f"/analyses/{job}").json()["status"] in ("queued", "running"):
        t0 = time.time()
        assert client.get("/health").status_code == 200
        latencies.append(time.time() - t0)
        time.sleep(0.2)
    assert len(latencies) >= 3, "scan finished too fast to test"
    assert max(latencies) < 1.0, latencies


def test_progress_is_reported_by_the_server(client):
    r = client.post("/analyses", data=FORM, files=files(reencoded("sample_normal_left.png"),
                                                        reencoded("sample_normal_right.png")))
    final, seen = _wait(client, r.json()["job_id"])
    assert final["status"] == "done"
    assert all(s["status"] == "done" for s in final["steps"])
    assert final["progress"] == 1.0
    assert final["result"]["per_eye"]["left"]["eye"] == "left"
    # progress only goes forward, and real sub-stages were reported
    values = [s["progress"] for s in seen]
    assert values == sorted(values)
    details = {s["detail"] for s in seen if s.get("detail")}
    assert any(d.startswith("Left eye") for d in details) and any(d.startswith("Right eye") for d in details)


def test_two_scans_at_once_both_complete(client):
    results = {}

    def post(key):
        results[key] = client.post("/predict", data=FORM, files=files(
            reencoded("sample_dr_left.png"), reencoded("sample_dr_right.png")))

    threads = [threading.Thread(target=post, args=(k,)) for k in ("a", "b")]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert results["a"].status_code == results["b"].status_code == 200
    ga = results["a"].json()["ophthalmic_diagnoses"]["diabetic_retinopathy"]["dr_grade"]
    gb = results["b"].json()["ophthalmic_diagnoses"]["diabetic_retinopathy"]["dr_grade"]
    assert ga == gb  # same input, same answer when run concurrently


def test_invalid_image_fails_the_job(client):
    junk = cv2.imencode(".png", np.full((400, 400, 3), 128, np.uint8))[1].tobytes()
    r = client.post("/analyses", data=FORM, files=files(junk, read("sample_normal_right.png")))
    final, _ = _wait(client, r.json()["job_id"])
    assert final["status"] == "failed" and final["error"]["status"] == 422
    assert "Left Eye" in final["error"]["message"]
    assert client.post("/predict", data=FORM, files=files(junk, junk)).status_code == 422


def test_unknown_job_is_404(client):
    assert client.get("/analyses/does-not-exist").status_code == 404


def test_queue_is_bounded():
    from api.jobs import JobQueue, QueueFull
    q = JobQueue(workers=1, max_pending=2)
    gate = threading.Event()
    q.submit(lambda p: gate.wait(5) or {})
    q.submit(lambda p: gate.wait(5) or {})
    with pytest.raises(QueueFull):
        q.submit(lambda p: {})
    gate.set()
    t0 = time.time()
    while q.active and time.time() - t0 < 5:
        time.sleep(0.01)
    assert q.active == 0
    q.submit(lambda p: {})  # capacity is released


def test_busy_server_returns_503(client, monkeypatch):
    import api.main as main
    from api.jobs import QueueFull

    def full(*a, **k):
        raise QueueFull("16 scans are already queued or running")
    monkeypatch.setattr(main.scan_queue, "submit", full)
    r = client.post("/analyses", data=FORM, files=files(read("sample_dr_left.png"), read("sample_dr_right.png")))
    assert r.status_code == 503 and "busy" in r.json()["error"].lower()


# ---------------------------------------------------------------- item 23
def test_demo_hash_list_matches_bundled_samples():
    with open(os.path.join(BACKEND, "database", "demo_images.json")) as f:
        listed = json.load(f)["sha256"]
    actual = {os.path.basename(p): hashlib.sha256(open(p, "rb").read()).hexdigest()
              for p in glob.glob(os.path.join(SAMPLES, "*.png"))}
    assert listed == actual


def test_demo_scans_are_kept_out_of_statistics(client):
    before = client.get("/api/stats").json()
    # A scan of the bundled sample photos is a demo, even if the client didn't say so
    demo = client.post("/predict", data=FORM, files=files(read("sample_dr_left.png"),
                                                          read("sample_dr_right.png"))).json()
    assert demo["metadata"]["is_demo"] is True
    # ... and so is anything the client marks as a demo (e.g. a preset profile)
    flagged = client.post("/predict", data={**FORM, "is_demo": "true"},
                          files=files(reencoded("sample_dr_left.png"), reencoded("sample_dr_right.png"))).json()
    assert flagged["metadata"]["is_demo"] is True
    real = client.post("/predict", data=FORM, files=files(reencoded("sample_dr_left.png"),
                                                          reencoded("sample_dr_right.png"))).json()
    assert real["metadata"]["is_demo"] is False

    after = client.get("/api/stats").json()
    assert after["total_screenings"] == before["total_screenings"] + 1
    assert after["demo_records"] == before["demo_records"] + 2
    assert client.get("/api/stats?include_demo=true").json()["total_screenings"] == after["total_screenings"] + after["demo_records"]

    ids = {r["id"] for r in client.get("/api/reports").json()["reports"]}
    assert real["metadata"]["report_id"] in ids
    assert demo["metadata"]["report_id"] not in ids
    with_demo = client.get("/api/reports?include_demo=true").json()["reports"]
    assert any(r["id"] == demo["metadata"]["report_id"] and r["is_demo"] for r in with_demo)


def test_no_fabricated_records_by_default(tmp_path, monkeypatch):
    import database.db as db
    monkeypatch.setattr(db, "DB_FILE", str(tmp_path / "fresh.db"))
    monkeypatch.delenv("OCUSCAN_SEED_DEMO", raising=False)
    db.init_db()
    assert db.get_clinical_stats(include_demo=True)["total_screenings"] == 0
    monkeypatch.setenv("OCUSCAN_SEED_DEMO", "1")
    monkeypatch.setattr(db, "DB_FILE", str(tmp_path / "seeded.db"))
    db.init_db()
    s = db.get_clinical_stats()
    assert s["total_screenings"] == 0 and s["demo_records"] == 3


def test_old_database_is_migrated_and_old_demo_rows_flagged(tmp_path, monkeypatch):
    import database.db as db
    path = str(tmp_path / "old.db")
    monkeypatch.setattr(db, "DB_FILE", path)
    monkeypatch.setenv("OCUSCAN_SEED_DEMO", "1")
    db.init_db()
    # Recreate the pre-fix schema (no is_demo column), keeping the seeded rows
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE old AS SELECT * FROM diagnostic_reports")
    con.execute("DROP TABLE diagnostic_reports")
    cols = [r[1] for r in con.execute("PRAGMA table_info(old)") if r[1] != "is_demo"]
    con.execute(f"CREATE TABLE diagnostic_reports AS SELECT {', '.join(cols)} FROM old")
    con.execute("DROP TABLE old")
    con.commit()
    con.close()
    db.init_db()
    s = db.get_clinical_stats()
    assert s["total_screenings"] == 0 and s["demo_records"] == 3


# ---------------------------------------------------------------- item 24
def test_dependencies_are_pinned():
    for req in ("requirements.txt", "requirements-dev.txt"):
        lines = [l.split("#")[0].strip() for l in open(os.path.join(BACKEND, req))]
        pkgs = [l for l in lines if l and not l.startswith("-")]
        assert pkgs, req
        assert all(re.match(r"^[A-Za-z0-9_.\[\]-]+==[0-9][\w.+]*$", l) for l in pkgs), (req, pkgs)


def test_weights_are_real_files_not_lfs_pointers():
    """If the weights move to Git LFS, a clone without `git lfs pull` has
    130-byte pointer files; the app refuses to start with a clear message."""
    for p in glob.glob(os.path.join(BACKEND, "model", "*.pth")):
        assert os.path.getsize(p) > 100_000, f"{p} is an LFS pointer: run `git lfs pull`"


# ---------------------------------------------------------------- item 25
CLAIMS = [r"FDA", r"SaMD", r"DICOM", r"HIPAA", r"ETDRS", r"DeepLab", r"Medical Dossier", r"official clinical"]


def test_frontend_makes_no_unsupported_claims():
    hits = []
    for p in glob.glob(os.path.join(FRONTEND_SRC, "**", "*.js"), recursive=True):
        if p.endswith(".test.js"):
            continue
        text = " ".join(open(p, encoding="utf-8").read().split())
        # Negative statements are fine ("not cleared by the FDA", "DICOM is not supported")
        sentences = [x for x in re.split(r"[.!?]", text) if not re.search(r"\bnot\b", x, re.I)]
        hits += [(os.path.relpath(p, FRONTEND_SRC), c) for c in CLAIMS if any(re.search(c, x) for x in sentences)]
    assert not hits, hits


def test_api_states_intended_use(client):
    for path in ("/", "/health"):
        assert "Not a medical device" in client.get(path).json()["intended_use"]
    caps = " ".join(client.get("/").json()["capabilities"])
    assert "ETDRS" not in caps and "ICDR" in caps
