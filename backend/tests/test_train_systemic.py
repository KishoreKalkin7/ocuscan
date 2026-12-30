"""
tools/train_systemic.py and utils/retinal_risk.py on a small synthetic
mBRSET-shaped dataset where the answer is known: one target depends on the
photos (diabetic retinopathy photos), another is random.
"""
import csv
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools import train_systemic as ts  # noqa: E402
from utils.retinal_risk import RetinalRiskModels, form_to_inputs  # noqa: E402

SAMPLES = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                       "frontend", "ocuscan-app", "public", "samples")


@pytest.fixture(scope="module")
def fake_mbrset(tmp_path_factory):
    root = tmp_path_factory.mktemp("mbrset")
    os.makedirs(root / "images")
    rng = np.random.default_rng(3)
    src = {k: cv2.imread(os.path.join(SAMPLES, f"sample_{k}_left.png")) for k in ("dr", "normal")}
    rows = []
    for p in range(36):
        sick = p % 2 == 0
        for eye in (1, 2):
            img = src["dr" if sick else "normal"]
            m = cv2.getRotationMatrix2D((img.shape[1] / 2, img.shape[0] / 2), rng.uniform(-10, 10), 1.0)
            img = cv2.convertScaleAbs(cv2.warpAffine(img, m, img.shape[1::-1]), alpha=rng.uniform(0.8, 1.15))
            name = f"{p}_{eye}"
            cv2.imwrite(str(root / "images" / f"{name}.jpg"), cv2.resize(img, (320, 320)))
            rows.append(dict(patient=p, file=name, laterality=eye, final_quality="yes", age=int(rng.integers(40, 80)),
                             sex=int(rng.integers(0, 2)), smoking=0, obesity=int(rng.integers(0, 2)),
                             systemic_hypertension=int(rng.integers(0, 2)), alcohol_consumption=0,
                             acute_myocardial_infarction=int(sick), nephropathy=int(p % 3 == 0)))
    rows.append(dict(rows[-1], patient=99, file="missing_photo"))  # skipped: no image
    with open(root / "labels_mbrset.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return str(root)


@pytest.fixture(scope="module")
def trained(fake_mbrset, tmp_path_factory):
    out = str(tmp_path_factory.mktemp("run"))
    rows = ts.load_mbrset(fake_mbrset)
    report = ts.run(rows, ["acute_myocardial_infarction", "nephropathy"], ts.MBRSET_CLINICAL, out, True, False,
                    folds=3, repeats=1, n_pca=8, n_boot=300, seed=0, save=True, min_positives=5,
                    permutations=39, dataset="synthetic")
    return out, report


def test_loader_reads_mbrset_layout(fake_mbrset):
    rows = ts.load_mbrset(fake_mbrset)
    assert len(rows) == 72 and len({r["patient_id"] for r in rows}) == 36  # missing photo skipped
    assert {r["eye"] for r in rows} == {"left", "right"}


def test_photo_signal_is_found_and_noise_is_not(trained):
    _, report = trained
    ami, neph = report["targets"]["acute_myocardial_infarction"], report["targets"]["nephropathy"]
    assert ami["combined"]["auc"] > 0.9 and ami["retina_adds_value"] is True
    assert ami["permutation_test"]["p_value"] <= 0.05
    assert "acute_myocardial_infarction" not in ami["clinical_inputs"]
    # nephropathy here depends on patient number only, not on the photos
    assert neph["retina_adds_value"] is False


def test_reports_are_written(trained):
    out, _ = trained
    for f in ("report.json", "report.md", "oof_acute_myocardial_infarction.csv", "embeddings.npz"):
        assert os.path.isfile(os.path.join(out, f))
    assert "Permutation p" in open(os.path.join(out, "report.md")).read()


def test_only_models_that_passed_are_loaded(trained):
    out, _ = trained
    models = RetinalRiskModels(out)
    assert [m["target"] for m in models.models] == ["acute_myocardial_infarction"]
    assert models.rejected == ["model_nephropathy.joblib"]
    emb = np.load(os.path.join(out, "embeddings.npz"), allow_pickle=True)["feats"][:2].mean(axis=0)
    res = models.predict(emb, form_to_inputs(62, "male", "never", "never", 31.0, True))
    (heart,) = res["heart"]
    assert 0 <= heart["probability_percent"] <= 100 and heart["dataset"] == "synthetic"
    assert res["kidney"] == []


def test_no_models_ship_with_the_app():
    # None are trained on real outcomes yet, so the report shows none.
    assert RetinalRiskModels().models == []


def test_form_mapping():
    x = form_to_inputs(55, "female", "current", "frequent", 24.0, None)
    assert x == {"age": 55.0, "sex": 0.0, "smoking": 1.0, "obesity": 0.0, "systemic_hypertension": None,
                 "alcohol_consumption": 1.0}
    assert form_to_inputs(55, "other", None, "", None, False)["sex"] is None


def test_cimt_loader(tmp_path):
    import json
    (tmp_path / "photos").mkdir()
    meta = {}
    for i, group in enumerate([1, 1, 3]):
        pid = str(1000 + i)
        meta[pid] = {"gender": i % 2, "thickness": 0.8 + 0.1 * i, "label": int(0.8 + 0.1 * i >= 0.9), "group": group,
                     "True_age": 50 + i, "right_eye": f"{pid}_R.png", "left_eye": f"{pid}_L.png"}
        for side in ("R", "L"):
            cv2.imwrite(str(tmp_path / "photos" / f"{pid}_{side}.jpg"), np.zeros((8, 8, 3), np.uint8))
    (tmp_path / "data_info.json").write_text(json.dumps(meta))
    rows = ts.load_cimt(str(tmp_path))
    assert len(rows) == 6  # .png names in the json resolve to the converted .jpg photos
    first = {r["patient_id"]: r for r in rows}
    assert first["1002"]["split"] == "test" and first["1002"]["cimt_thick"] == 1.0
    assert first["1000"]["age"] == 50 and first["1000"]["cimt_thick"] == 0.0
