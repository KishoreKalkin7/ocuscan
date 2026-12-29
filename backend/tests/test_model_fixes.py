"""
Regression tests for the systemic-risk / neural-network fixes:
  7. network output no longer hidden inside a capped points total
  8. network is documented and used as age+sex only; BMI now used (in the rule-based index)
  9. no unverifiable AUC / "10-year" claims; evaluation script provided
 10. network runs at the training size recorded in model_config.json
 11. GradCAM explains the real prediction (real other eye, real age/sex, both eyes)
"""
import csv
import json
import os
import sys

import pytest
import torch

BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLES = os.path.join(BACKEND, "..", "frontend", "ocuscan-app", "public", "samples")
MODEL = os.path.join(BACKEND, "model", "ocuscan_best.pth")
sys.path.insert(0, BACKEND)

from utils.predictor import OcuScanPredictor, SingleEyeCAMWrapper, risk_factor_burden  # noqa: E402


def _bytes(name):
    with open(os.path.join(SAMPLES, name), "rb") as f:
        return f.read()


@pytest.fixture(scope="module")
def predictor():
    return OcuScanPredictor(MODEL)


@pytest.fixture(scope="module")
def dr_pair():
    return _bytes("sample_dr_left.png"), _bytes("sample_dr_right.png")


# ---- 10. input size --------------------------------------------------------
def test_uses_training_size_from_config(predictor):
    with open(os.path.join(BACKEND, "model", "model_config.json")) as f:
        cfg = json.load(f)
    assert predictor.img_size == cfg["img_size"] == 256
    t, disp = predictor.preprocess(_bytes("sample_normal_left.png"))
    assert tuple(t.shape) == (3, 256, 256) and disp.shape == (256, 256, 3)


# ---- 7. network output is reported as-is, separately from the rule-based index
def test_model_output_independent_of_non_model_inputs(predictor, dr_pair):
    a = predictor.predict(*dr_pair, age=60, gender="male", explain=False)
    b = predictor.predict(*dr_pair, age=60, gender="male", blood_pressure="170/105", diabetes=True,
                          smoking="current", family_history=True, height=170, weight=100,
                          dr_grade=2, explain=False)
    # BP, diabetes, smoking etc. are not network inputs: its output must not move ...
    assert a["heart_risk"]["model_output"]["value"] == b["heart_risk"]["model_output"]["value"]
    # ... while the rule-based index does, and says it is rule-based.
    assert b["heart_risk"]["score"] > a["heart_risk"]["score"]
    assert b["heart_risk"]["score_type"] == "risk_factor_burden"
    assert b["heart_risk"]["model_output"]["calibrated"] is False


def test_model_output_matches_network(predictor, dr_pair):
    r = predictor.predict(*dr_pair, age=62, gender="male", explain=False)
    lt, _ = predictor.preprocess(dr_pair[0])
    rt, _ = predictor.preprocess(dr_pair[1])
    with torch.no_grad():
        h, k = predictor.model(lt.unsqueeze(0), rt.unsqueeze(0), torch.tensor([[0.62, 1.0]]))
    assert r["heart_risk"]["model_output"]["value"] == pytest.approx(h.item(), abs=1e-4)
    assert r["kidney_risk"]["model_output"]["value"] == pytest.approx(k.item(), abs=1e-4)


def test_model_output_differs_between_samples(predictor):
    n = predictor.predict(_bytes("sample_normal_left.png"), _bytes("sample_normal_right.png"),
                          age=62, gender="male", explain=False)
    d = predictor.predict(_bytes("sample_dr_left.png"), _bytes("sample_dr_right.png"),
                          age=62, gender="male", explain=False)
    # The old pipeline added the same capped 15 points for both; the raw outputs differ.
    assert d["heart_risk"]["model_output"]["value"] != n["heart_risk"]["model_output"]["value"]
    assert d["kidney_risk"]["model_output"]["value"] > n["kidney_risk"]["model_output"]["value"]


# ---- 8. metadata: age + sex only; "other" sex is averaged, not treated as female
def test_other_sex_is_average_of_male_and_female(predictor, dr_pair):
    vals = {g: predictor.predict(*dr_pair, age=50, gender=g, explain=False)["heart_risk"]["model_output"]["value"]
            for g in ("male", "female", "other")}
    lo, hi = sorted((vals["male"], vals["female"]))
    assert lo - 1e-4 <= vals["other"] <= hi + 1e-4
    assert vals["other"] != pytest.approx(vals["female"], abs=1e-6) or vals["male"] == vals["female"]


def test_risk_factor_index_is_transparent_and_uses_bmi():
    r = risk_factor_burden(62, "male", "148/92", True, "former", True, bmi=31.0, dr_grade=None)
    heart = r["heart"]
    assert heart["score"] == pytest.approx(sum(f["points"] for f in heart["factors"]))
    assert any("BMI" in f["factor"] for f in heart["factors"])
    assert "not a 10-year risk" in heart["explanation"]
    healthy = risk_factor_burden(34, "female", "118/76", False, "never", False, bmi=21.3, dr_grade=0)
    assert healthy["heart"]["score"] == 0 and healthy["heart"]["label"] == "LOW"
    missing = risk_factor_burden(50, "female", None, False, "never", False, bmi=None, dr_grade=0)
    assert set(missing["heart"]["missing_inputs"]) == {"blood pressure", "height/weight (BMI)"}


# ---- 11. GradCAM explains the real prediction --------------------------------
def test_cam_wrapper_reproduces_real_prediction(predictor, dr_pair):
    lt, _ = predictor.preprocess(dr_pair[0])
    rt, _ = predictor.preprocess(dr_pair[1])
    meta, _ = predictor.encode_metadata(62, "male")
    with torch.no_grad():
        h_real, k_real = predictor.model(lt.unsqueeze(0), rt.unsqueeze(0), meta)
        right_feat = predictor.model.encoder(rt.unsqueeze(0))
        left_feat = predictor.model.encoder(lt.unsqueeze(0))
        h_left = SingleEyeCAMWrapper(predictor.model, right_feat, meta, "left", "heart")(lt.unsqueeze(0))
        k_right = SingleEyeCAMWrapper(predictor.model, left_feat, meta, "right", "kidney")(rt.unsqueeze(0))
    assert h_left.item() == pytest.approx(h_real.item(), abs=1e-5)
    assert k_right.item() == pytest.approx(k_real.item(), abs=1e-5)


def test_heatmaps_for_both_eyes_and_no_hook_leak(predictor, dr_pair):
    before = len(predictor.model.encoder.conv_head._forward_hooks)
    r = predictor.predict(*dr_pair, age=62, gender="male")
    for task in ("heart_risk", "kidney_risk"):
        assert r[task]["gradcam"] and r[task]["gradcam_right"]
        assert r[task]["gradcam"] != r[task]["gradcam_right"]
    assert len(predictor.model.encoder.conv_head._forward_hooks) == before


def test_heatmap_depends_on_other_eye(predictor):
    left = _bytes("sample_dr_left.png")
    a = predictor.predict(left, _bytes("sample_dr_right.png"), age=62, gender="male")
    b = predictor.predict(left, _bytes("sample_normal_right.png"), age=62, gender="male")
    # Same left image, different right eye: the left-eye heatmap must change
    assert a["heart_risk"]["gradcam"] != b["heart_risk"]["gradcam"]


# ---- 9. claims and evaluation ---------------------------------------------
def test_model_info_flags_unverified_metrics(predictor, dr_pair):
    info = predictor.predict(*dr_pair, age=50, gender="female", explain=False)["model_info"]
    assert info["metrics_verified"] is False and info["patient_inputs"] == ["age / 100", "sex (male = 1)"]


def test_evaluation_script_runs(tmp_path):
    from tools.evaluate_model import main
    rows = [("sample_dr_left.png", "sample_dr_right.png", 62, "male", 1, 1),
            ("sample_normal_left.png", "sample_normal_right.png", 40, "female", 0, 0),
            ("sample_dr_right.png", "sample_dr_left.png", 55, "female", 1, 0),
            ("sample_normal_right.png", "sample_normal_left.png", 35, "male", 0, 1)]
    path = tmp_path / "labels.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["left_image", "right_image", "age", "sex", "heart_label", "kidney_label"])
        for r in rows:
            w.writerow([os.path.join(os.path.abspath(SAMPLES), r[0]), os.path.join(os.path.abspath(SAMPLES), r[1]), *r[2:]])
    report = main([str(path), "--out", str(tmp_path / "pred.csv")])
    assert report["heart"]["n"] == 4 and report["heart"]["auc"] is not None
    assert (tmp_path / "pred.csv").exists()
