"""
Regression tests for the image-analysis fixes:
 12. both eyes analysed; patient result = worse eye; swap/duplicate checks
 13. trained segmentation weights are loaded when present, with a safe fallback
 14. AVR measured from vessel calibres (not derived from tortuosity); papilloedema not faked
 15. overlays line up on non-square photos
 16. measurements carry a physical scale (micrometres) that is resolution-independent
 17. failed measurements are None / "Not measurable", never a plausible default
"""
import json
import os
import sys

import cv2
import numpy as np
import pytest
import torch

BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLES = os.path.join(BACKEND, "..", "frontend", "ocuscan-app", "public", "samples")
sys.path.insert(0, BACKEND)

from diagnosis.hypertensive_grader import HypertensiveRetinopathyGrader  # noqa: E402
from morphometrics import (BifurcationAnalyzer, FractalAnalyzer, TortuosityAnalyzer,  # noqa: E402
                           VesselCalibreAnalyzer, microns_per_pixel)
from morphometrics.vessel_calibre import knudtson  # noqa: E402
from segmentation import OpticDiscSegmentor, RetinalPreprocessor, VesselSegmentor  # noqa: E402
from segmentation.models.disc_cup import DEFAULT_CONFIG, build_disc_cup_model  # noqa: E402
from segmentation.models.vessel_unet import VesselUNet  # noqa: E402

png = lambda im: cv2.imencode(".png", im)[1].tobytes()
read = lambda n: cv2.imread(os.path.join(SAMPLES, n))


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import database.db as db
    db.DB_FILE = str(tmp_path_factory.mktemp("db") / "t.db")
    db.init_db()
    from fastapi.testclient import TestClient
    import api.main as main
    return TestClient(main.app)


def _post(client, left, right, **form):
    data = dict(age=60, gender="male", diabetes="true", diabetes_type="type2", blood_pressure="130/80")
    data.update(form)
    return client.post("/predict", data=data, files={"left_eye": ("l.png", png(read(left)), "image/png"),
                                                     "right_eye": ("r.png", png(read(right)), "image/png")}).json()


# ---- 12. both eyes ---------------------------------------------------------
def test_right_eye_disease_is_found(client):
    j = _post(client, "sample_normal_left.png", "sample_dr_right.png")
    dr = j["ophthalmic_diagnoses"]["diabetic_retinopathy"]
    assert j["per_eye"]["left"]["diabetic_retinopathy"]["dr_grade"] == 0
    assert j["per_eye"]["right"]["diabetic_retinopathy"]["dr_grade"] >= 2
    assert dr["dr_grade"] >= 2 and dr["worse_eye"] == "right" and dr["icd10_code"].endswith("1")
    assert j["lesion_breakdown"]["per_eye"]["left"]["total_lesion_count"] == 0


def test_patient_result_does_not_depend_on_upload_order(client):
    a = _post(client, "sample_dr_left.png", "sample_normal_right.png")
    b = _post(client, "sample_normal_right.png", "sample_dr_left.png")
    da, db = a["ophthalmic_diagnoses"]["diabetic_retinopathy"], b["ophthalmic_diagnoses"]["diabetic_retinopathy"]
    assert da["dr_grade"] == db["dr_grade"]
    assert a["per_eye"]["left"]["diabetic_retinopathy"]["dr_grade"] == b["per_eye"]["right"]["diabetic_retinopathy"]["dr_grade"]
    # ... and the swapped upload is flagged
    assert any("swapped" in w for w in b["analysis_warnings"])
    assert not any("swapped" in w for w in a["analysis_warnings"])


def test_same_eye_twice_is_flagged(client):
    j = _post(client, "sample_dr_left.png", "sample_dr_left.png")
    assert any("uploaded twice" in w for w in j["analysis_warnings"])


def test_both_eyes_have_image_layers(client):
    j = _post(client, "sample_normal_left.png", "sample_normal_right.png")
    for k in ("raw_fundus", "vessel_overlay", "optic_disc_overlay", "lesion_overlay", "av_overlay"):
        assert j["visual_layers"][k] and j["visual_layers"][f"{k}_right"]


# ---- 13. trained weights ---------------------------------------------------
def test_segmentors_load_trained_weights_and_report_it(tmp_path):
    vm = VesselUNet(in_channels=1, out_channels=1, features=[8, 16, 32, 64])
    torch.save(vm.state_dict(), tmp_path / "vessel_unet.pth")
    (tmp_path / "vessel_unet.json").write_text(json.dumps({"features": [8, 16, 32, 64], "threshold": 0.5}))
    dm = build_disc_cup_model({**DEFAULT_CONFIG, "features": [8, 16, 32, 64]})
    torch.save(dm.state_dict(), tmp_path / "disc_cup_unet.pth")
    (tmp_path / "disc_cup_unet.json").write_text(json.dumps({**DEFAULT_CONFIG, "features": [8, 16, 32, 64]}))
    v, o = VesselSegmentor(str(tmp_path / "vessel_unet.pth")), OpticDiscSegmentor(str(tmp_path / "disc_cup_unet.pth"))
    assert v.model_info["method"] == "unet" and o.model_info["method"] == "disc_cup_roi_unet"
    b = png(read("sample_normal_left.png"))
    assert v.segment(b)["stats"]["method"] == "unet"
    assert o.segment(b)["method"] == "disc_cup_roi_unet"


def test_missing_or_broken_weights_fall_back(tmp_path):
    bad = tmp_path / "vessel_unet.pth"
    bad.write_bytes(b"not a checkpoint")
    assert VesselSegmentor(str(bad)).model_info["method"] == "frangi"
    assert OpticDiscSegmentor(str(tmp_path / "missing.pth")).model_info["method"] == "classical"


def test_health_reports_engines(client):
    h = client.get("/health").json()
    assert h["vessel_segmentation"]["method"] in ("frangi", "unet")
    assert "U-Net" not in json.dumps(h) or h["vessel_segmentation"]["method"] == "unet"


# ---- 14. artery/vein ratio ---------------------------------------------------
def test_knudtson_formula():
    # two vessels: 0.88 * sqrt(a^2 + b^2)
    assert knudtson([100, 80], 0.88) == pytest.approx(0.88 * np.hypot(100, 80))
    # six vessels -> three pairs -> ... single value; uses only the six widest
    w = [150, 140, 130, 120, 110, 100, 10]
    assert knudtson(w, 0.95) == pytest.approx(knudtson(w[:6], 0.95))


def test_fwhm_width_measurement_is_accurate():
    a = VesselCalibreAnalyzer()
    for true_w in (4.0, 7.0, 12.0):
        offsets = np.arange(-30, 30.01, 0.5)
        prof = np.full_like(offsets, 150.0)
        prof[np.abs(offsets) <= true_w / 2] = 90.0
        prof = cv2.GaussianBlur(prof.reshape(1, -1).astype(np.float32), (0, 0), 1.0).ravel()
        w, _, _ = a._fwhm(prof, offsets)
        assert w == pytest.approx(true_w, abs=0.75)


def test_avr_is_measured_on_the_photo(client):
    j = _post(client, "sample_normal_left.png", "sample_normal_right.png")
    for eye in ("left", "right"):
        c = j["per_eye"][eye]["vessel_calibre"]
        assert c["measurable"] and 0.5 < c["avr"] < 1.0
        assert c["arterioles_used"] >= 3 and c["venules_used"] >= 3 and c["unit"] == "um"
        assert 80 < c["crae"] < 300 and 120 < c["crve"] < 400   # plausible micrometre range


def test_hypertension_grade_not_from_tortuosity_and_no_fake_papilledema():
    g = HypertensiveRetinopathyGrader()
    none = {"hemorrhages_count": 0, "cotton_wool_spots_count": 0, "hard_exudates_count": 0}
    very_tortuous = {"mean_arc_to_chord_ratio": 1.6}
    r = g.grade(very_tortuous, {}, none, {"disc_area_px": 10 ** 6}, calibre_data={"measurable": False})
    assert r["kwb_grade"] == 0 and r["estimated_avr_ratio"] is None
    assert r["microvascular_markers"]["papilledema_assessed"] is False
    narrow = g.grade({}, {}, none, calibre_data={"measurable": True, "avr": 0.5, "quality": "good"})
    assert narrow["kwb_grade"] == 1


# ---- 15. alignment ---------------------------------------------------------
def test_overlays_align_on_non_square_photos():
    vs = VesselSegmentor()
    img = read("sample_dr_left.png")
    wide = cv2.copyMakeBorder(img, 0, 0, 200, 200, cv2.BORDER_CONSTANT, value=0)
    sq = cv2.resize(vs.segment(png(img))["binary_mask_full"], (600, 600), interpolation=cv2.INTER_NEAREST) > 0
    truth = np.zeros((600, 1000), bool); truth[:, 200:800] = sq
    drawn = vs.segment(png(wide))["binary_mask_full"] > 0
    # Share of drawn vessel pixels that sit on (within 3 px of) a real vessel.
    # (Plain overlap is lower because the wide photo gets fewer pixels on the
    # 512-px canvas, so fewer fine vessels are found; that is not misalignment.)
    dist = cv2.distanceTransform((~truth).astype(np.uint8), cv2.DIST_L2, 3)
    assert (dist[drawn] <= 3).mean() > 0.95   # was 0.23 with the old stretched overlay


# ---- 16. physical scale ------------------------------------------------------
def test_scale_is_resolution_independent(client):
    from analysis.pipeline import EyePipeline  # noqa: F401  (pipeline used by the API)
    import api.main as main
    p = main.eye_pipeline
    patient = {"diabetes": False}
    small = p.analyse_eye(png(read("sample_normal_left.png")), "left", patient)["measurements"]
    big = p.analyse_eye(png(cv2.resize(read("sample_normal_left.png"), (1200, 1200))), "left", patient)["measurements"]
    assert big["um_per_px"] < small["um_per_px"]
    assert big["vertical_disc_diameter_mm"] == pytest.approx(small["vertical_disc_diameter_mm"], rel=0.1)
    assert 1.2 < small["vertical_disc_diameter_mm"] < 2.6


def test_camera_fov_setting_changes_scale(monkeypatch):
    a = microns_per_pixel(500)
    monkeypatch.setenv("OCUSCAN_CAMERA_FOV_DEG", "30")
    assert microns_per_pixel(500) == pytest.approx(a * 30 / 45)


# ---- 17. no hidden defaults ------------------------------------------------
def test_empty_vessel_map_gives_none_not_defaults():
    empty = np.zeros((512, 512), np.uint8)
    assert TortuosityAnalyzer().analyze(empty)["mean_arc_to_chord_ratio"] is None
    assert FractalAnalyzer().analyze(empty)["fractal_dimension"] is None
    b = BifurcationAnalyzer().analyze(empty)
    assert b["mean_branching_angle_deg"] is None and b["mean_murray_law_ratio"] is None
    c = VesselCalibreAnalyzer().analyze(None, None, None, None, None)
    assert c["avr"] is None and not c["measurable"]


def test_unmeasurable_values_reported_as_such():
    from analysis.pipeline import EyePipeline
    rows = EyePipeline._biomarkers({"cdr": None, "avr": None}, {"cdr": 0.3, "avr": None}, {}, {})
    cdr = next(r for r in rows if r["parameter"].startswith("Cup-to-Disc"))
    avr = next(r for r in rows if r["parameter"].startswith("Arteriole"))
    assert "OS Not measurable" in cdr["value"] and cdr["value_right"] == 0.3
    assert avr["status"] == "Not measurable"
