"""
Regression tests for the clinical-safety fixes.

Run from the backend folder:
    pip install pytest httpx
    pytest -q tests

The bundled samples are one real fundus photo: the "normal" pair is that
photo (and its mirror image), and the "dr" pair is the same photo with
lesions painted on. Subtracting the two gives exact ground-truth lesion
locations, which the lesion tests use.
"""
import json
import os
import sys

import cv2
import numpy as np
import pytest

BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLES = os.path.join(BACKEND, "..", "frontend", "ocuscan-app", "public", "samples")
sys.path.insert(0, BACKEND)

from diagnosis.dr_grader import DiabeticRetinopathyGrader  # noqa: E402
from diagnosis.glaucoma_assessor import GlaucomaAssessor  # noqa: E402
from segmentation import LesionDetector, OpticDiscSegmentor, VesselSegmentor  # noqa: E402
from utils.image_validator import validate_image  # noqa: E402


def _read(name):
    return cv2.imread(os.path.join(SAMPLES, name))


def _png(img):
    return cv2.imencode(".png", img)[1].tobytes()


def _lesions(ma=0, he=0, ex=0, cws=0, quads=None):
    d = {"microaneurysms_count": ma, "hemorrhages_count": he,
         "hard_exudates_count": ex, "cotton_wool_spots_count": cws}
    if quads is not None:
        d["quadrants_with_hemorrhages"] = quads
    return d


# --------------------------------------------------------------- DR grading
class TestDRGrading:
    g = DiabeticRetinopathyGrader()

    @pytest.mark.parametrize("lesions, expected", [
        (_lesions(), 0),
        (_lesions(ma=60), 1),                       # MAs only = mild, however many
        (_lesions(ex=1), 2),                        # any exudate = more than MAs only
        (_lesions(he=1), 2),
        (_lesions(cws=1), 2),
        (_lesions(he=25, cws=8), 3),                # >= 20 haemorrhages, no quadrant data
        (_lesions(he=25, cws=8, quads=4), 3),
        (_lesions(he=25, quads=2), 2),              # 4-2-1 needs all four quadrants
    ])
    def test_icdr_grades(self, lesions, expected):
        assert self.g.grade(lesions, diabetes=True, diabetes_type="type2")["dr_grade"] == expected

    def test_never_claims_proliferative(self):
        r = self.g.grade(_lesions(ma=500, he=200, ex=100, cws=50), diabetes=True, diabetes_type="type2")
        assert r["dr_grade"] == 3
        assert any("proliferative" in x.lower() for x in r["limitations"])

    def test_no_fixed_confidence(self):
        assert self.g.grade(_lesions(he=3))["confidence"] is None

    def test_icd10_depends_on_diabetes(self):
        assert self.g.grade(_lesions(ma=2), diabetes=True, diabetes_type="type2", eye="left")["icd10_code"] == "E11.3292"
        assert self.g.grade(_lesions(he=2), diabetes=True, diabetes_type="type1", eye="right")["icd10_code"] == "E10.3391"
        assert self.g.grade(_lesions(he=2), diabetes=False)["icd10_code"] == "H35.00"
        assert self.g.grade(_lesions(he=2), diabetes=True, diabetes_type="unknown")["icd10_code"] is None
        assert self.g.grade(_lesions(), diabetes=True, diabetes_type="type2")["icd10_code"] is None
        for diabetic in (False, None):
            code = self.g.grade(_lesions(he=2), diabetes=diabetic)["icd10_code"]
            assert not (code or "").startswith(("E10", "E11"))


# ----------------------------------------------------------------- glaucoma
class TestGlaucoma:
    a = GlaucomaAssessor()

    def test_reads_segmentor_keys(self):
        r = self.a.evaluate({"cdr": 0.55, "vcdr": 0.78, "isnt_compliant": False, "cdr_measurable": True,
                             "rim_thickness": {"inferior": 40, "superior": 50, "nasal": 60, "temporal": 30}},
                            eye="left")
        assert r["vertical_cup_to_disc_ratio"] == 0.78
        assert r["diagnosis_category"].startswith("Glaucoma suspect")
        assert r["icd10_code"] == "H40.022"

    def test_normal_disc(self):
        r = self.a.evaluate({"cdr": 0.2, "vcdr": 0.35, "isnt_compliant": True, "cdr_measurable": True})
        assert r["diagnosis_category"] == "No suspicious cupping" and r["icd10_code"] is None

    def test_unmeasurable_is_not_reported_as_normal(self):
        r = self.a.evaluate({"cdr": None, "vcdr": None, "cdr_measurable": False,
                             "failure_reason": "No optic disc visible."})
        assert r["diagnosis_category"] == "Not assessable"
        assert r["vertical_cup_to_disc_ratio"] is None and r["urgency_level"] >= 1

    def test_legacy_keys_still_accepted(self):
        r = self.a.evaluate({"cup_to_disc_ratio": 0.5, "vertical_cdr": 0.72})
        assert r["vertical_cup_to_disc_ratio"] == 0.72


# --------------------------------------------------------------- optic disc
@pytest.fixture(scope="module")
def disc_segmentor():
    return OpticDiscSegmentor()


@pytest.mark.parametrize("name", ["sample_normal_left.png", "sample_normal_right.png"])
def test_optic_disc_is_disc_sized(disc_segmentor, name):
    img = _read(name)
    r = disc_segmentor.segment(_png(img))
    assert r["disc_found"] and r["cdr_measurable"]
    # A disc is ~2% of a 45-degree field; the old code returned ~75%.
    assert r["disc_area_px"] / r["disc_mask"].size < 0.06
    assert 0.2 <= r["vcdr"] <= 0.8
    # Disc is on the side the eye's anatomy says, fovea on the other side
    dx, fx = r["disc_center_full"][0], r["fovea_center_full"][0]
    assert (dx < img.shape[1] / 2) == ("left" in name) and (fx > dx) == ("left" in name)


def test_isnt_quadrants_follow_the_eye(disc_segmentor):
    left = disc_segmentor.segment(_png(_read("sample_normal_left.png")))["rim_thickness"]
    right = disc_segmentor.segment(_png(_read("sample_normal_right.png")))["rim_thickness"]
    # The right sample is the mirror image: nasal/temporal must match, not swap
    assert abs(left["nasal"] - right["nasal"]) < 5 and abs(left["temporal"] - right["temporal"]) < 5


def test_no_disc_on_blank_retina(disc_segmentor):
    blank = np.zeros((600, 600, 3), np.uint8)
    cv2.circle(blank, (300, 300), 280, (40, 90, 200), -1)
    r = disc_segmentor.segment(_png(blank))
    assert not r["cdr_measurable"] and r["cdr"] is None


# ------------------------------------------------------------------ lesions
@pytest.fixture(scope="module")
def pipeline():
    vs, ods, ld = VesselSegmentor(), OpticDiscSegmentor(), LesionDetector()

    def run(img):
        b = _png(img)
        v, od = vs.segment(b), ods.segment(b)
        return ld.detect_lesions(img, v["binary_mask_full"],
                                 od["disc_mask_full"] if od["disc_found"] else None,
                                 od["disc_center_full"], od["fovea_center_full"],
                                 od["disc_diameter_full"] if od["disc_found"] else None)
    return run


@pytest.mark.parametrize("side", ["left", "right"])
def test_healthy_eye_has_no_lesions(pipeline, side):
    r = pipeline(_read(f"sample_normal_{side}.png"))
    assert r["total_lesion_count"] == 0, r["lesion_summary"]


@pytest.mark.parametrize("side", ["left", "right"])
def test_painted_lesions_are_found(pipeline, side):
    dr, normal = _read(f"sample_dr_{side}.png"), _read(f"sample_normal_{side}.png")
    diff = np.abs(dr.astype(int) - normal.astype(int)).sum(2) > 30
    n_dark = cv2.connectedComponents((diff & (dr.sum(2) < normal.sum(2))).astype(np.uint8))[0] - 1
    n_bright = cv2.connectedComponents((diff & (dr.sum(2) > normal.sum(2))).astype(np.uint8))[0] - 1
    r = pipeline(dr)
    red = r["microaneurysms_count"] + r["hemorrhages_count"]
    bright = r["hard_exudates_count"] + r["cotton_wool_spots_count"]
    assert 0.85 * n_dark <= red <= n_dark + 2
    assert 0.8 * n_bright <= bright <= n_bright + 2


def test_non_square_photo_gives_same_counts(pipeline):
    img = _read("sample_dr_left.png")
    wide = cv2.copyMakeBorder(img, 0, 0, 200, 200, cv2.BORDER_CONSTANT, value=0)
    a, b = pipeline(img), pipeline(wide)
    assert abs(a["total_lesion_count"] - b["total_lesion_count"]) <= 3


# ---------------------------------------------------------------- validator
@pytest.mark.parametrize("name", ["sample_normal_left.png", "sample_dr_right.png"])
def test_fundus_photos_accepted(name):
    assert validate_image(_png(_read(name)))["valid"]


def _negatives():
    rng = np.random.default_rng(0)
    img = _read("sample_normal_left.png")
    return {
        "noise": rng.integers(0, 255, (600, 600, 3), dtype=np.uint8),
        "gradient": cv2.merge([np.tile(np.linspace(40, 200, 600, dtype=np.uint8), (600, 1))] * 3),
        "black": np.zeros((600, 600, 3), np.uint8),
        "white": np.full((600, 600, 3), 255, np.uint8),
        "greyscale": cv2.merge([img[:, :, 1]] * 3),
        "heavy_blur": cv2.GaussianBlur(img, (0, 0), 8),
    }


@pytest.mark.parametrize("kind", list(_negatives().keys()))
def test_non_fundus_rejected(kind):
    assert not validate_image(_png(_negatives()[kind]))["valid"]


def test_undecodable_rejected():
    assert not validate_image(b"not an image")["valid"]


# ---------------------------------------------------------------------- API
@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import database.db as db
    db.DB_FILE = str(tmp_path_factory.mktemp("db") / "test.db")  # never touch the real DB
    db.init_db()
    from fastapi.testclient import TestClient
    import api.main as main
    return TestClient(main.app)


def _post(client, left, right, **form):
    data = dict(age=34, gender="female", smoking="never", diabetes="false",
                family_history="false", blood_pressure="118/76")
    data.update(form)
    return client.post("/predict", data=data, files={
        "left_eye": ("l.png", left, "image/png"), "right_eye": ("r.png", right, "image/png")})


def test_api_rejects_noise(client):
    noise = _png(np.random.default_rng(1).integers(0, 255, (600, 600, 3), dtype=np.uint8))
    r = _post(client, noise, noise)
    assert r.status_code == 422 and "fundus" in r.json()["error"]


def test_api_healthy_eye_healthy_patient_is_routine(client):
    r = _post(client, _png(_read("sample_normal_left.png")), _png(_read("sample_normal_right.png")))
    assert r.status_code == 200
    j = r.json()
    assert j["ophthalmic_diagnoses"]["diabetic_retinopathy"]["dr_grade"] == 0
    assert j["lesion_breakdown"]["total_lesion_count"] == 0
    assert j["triage_summary"]["badge"] == "NORMAL"


def test_api_glaucoma_uses_measured_ratio(client):
    r = _post(client, _png(_read("sample_normal_left.png")), _png(_read("sample_normal_right.png")))
    g = r.json()["ophthalmic_diagnoses"]["glaucoma"]
    assert g["vertical_cup_to_disc_ratio"] is not None and g["vertical_cup_to_disc_ratio"] != 0.40
    shown = next(b for b in r.json()["biomarkers"] if b["parameter"].startswith("Vertical CDR"))
    assert shown["value_left"] == pytest.approx(g["per_eye"]["left"]["vertical_cup_to_disc_ratio"], abs=0.001)
    assert shown["value_right"] == pytest.approx(g["per_eye"]["right"]["vertical_cup_to_disc_ratio"], abs=0.001)


def test_api_systemic_risk_is_labelled_and_does_not_escalate_alone(client):
    # Healthy eyes, high-risk patient form: risk factors -> referral (2), not urgent care
    r = _post(client, _png(_read("sample_normal_left.png")), _png(_read("sample_normal_right.png")),
              age=70, gender="male", diabetes="true", diabetes_type="type2", smoking="current",
              family_history="true", blood_pressure="165/100", height="170", weight="95")
    j = r.json()
    heart = j["systemic_risk"]["heart_risk"]
    assert heart["label"] == "HIGH" and heart["percent"] >= 20
    assert heart["score_type"] == "who_cvd_10yr_percent" and heart["method"].startswith("WHO 2019")
    assert heart["model_output"]["calibrated"] is False
    kidney = j["systemic_risk"]["kidney_risk"]
    assert kidney["score_type"] == "scored_points" and kidney["positive"]  # age 4 + BP 1 + diabetes 1
    assert j["triage_summary"]["badge"] == "MODERATE"
    assert j["visual_layers"]["gradcam_heart_right"].startswith("data:image/png;base64,")
    assert j["systemic_risk"]["model_info"]["metrics_verified"] is False
    text = json.dumps(j["systemic_risk"]).lower()
    assert "accuracy" not in text


def test_api_dr_sample_diabetic(client):
    r = _post(client, _png(_read("sample_dr_left.png")), _png(_read("sample_dr_right.png")),
              diabetes="true", diabetes_type="type2", age=62)
    dr = r.json()["ophthalmic_diagnoses"]["diabetic_retinopathy"]
    assert dr["dr_grade"] >= 2 and dr["icd10_code"].startswith("E11.3")
