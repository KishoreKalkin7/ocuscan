"""
The heart and kidney results are validated clinical scores:
- WHO 2019 10-year cardiovascular risk (ported, checked against the WHO
  working group's Stata reference results)
- SCORED kidney disease screen
"""
import csv
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from diagnosis.systemic_risk import heart_risk, kidney_risk, who_cvd_risk_raw, who_regions  # noqa: E402

REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "who_stata_reference.csv")


def _rows():
    with open(REF, newline="") as f:
        return list(csv.DictReader(f))


@pytest.mark.parametrize("row", _rows(), ids=lambda r: f"{r['country']}-{r['sex']}-{r['age']}")
def test_who_models_match_stata_reference(row):
    common = dict(age=float(row["age"]), sex=row["sex"], sbp=float(row["sbp"]), smoking=row["smoking"] == "1",
                  year=int(row["year"]), country=row["country"], recalibration=row["recalibration"])
    lab = who_cvd_risk_raw(**common, cholesterol_mmol=float(row["cholesterol"]), diabetes=row["diabetes"] == "1")
    nonlab = who_cvd_risk_raw(**common, bmi=float(row["bmi"]))
    assert lab == pytest.approx(float(row["ref_lab"]), abs=1e-8)
    assert nonlab == pytest.approx(float(row["ref_nonlab"]), abs=1e-8)


def test_all_21_regions_available():
    assert len(who_regions()) == 21 and "south_asia" in who_regions()


def test_risk_rises_with_each_risk_factor():
    base = dict(age=55, sex="male", sbp=120, smoking=False, bmi=24)
    r0 = who_cvd_risk_raw(**base)
    assert who_cvd_risk_raw(**{**base, "sbp": 160}) > r0
    assert who_cvd_risk_raw(**{**base, "smoking": True}) > r0
    assert who_cvd_risk_raw(**{**base, "age": 70}) > r0
    assert who_cvd_risk_raw(**{**base, "bmi": 32}) > r0


def test_heart_report_uses_lab_model_when_cholesterol_known():
    r = heart_risk(60, "male", 150, "current", 27, 230, True, False)
    assert r["model"] == "laboratory" and "total cholesterol" in r["inputs_used"]
    expected = who_cvd_risk_raw(60, "male", 150, True, cholesterol_mmol=230 / 38.67, diabetes=True)
    assert r["percent"] == pytest.approx(round(expected * 100, 1))


def test_heart_report_limits():
    assert heart_risk(35, "male", 130, "never", 24, None, False, False)["percent"] is None  # under 40
    known = heart_risk(60, "male", 130, "never", 24, None, False, True)
    assert known["percent"] is None and known["label"] == "HIGH"  # existing CVD: equations don't apply
    diab = heart_risk(60, "male", 130, "never", 24, None, True, False)
    assert any("underestimates risk in people with diabetes" in n for n in diab["notes"])
    other = heart_risk(60, "other", 130, "never", 24, None, False, False)
    lo, hi = other["range_percent"]
    assert lo < hi and other["percent"] == hi


def test_scored_points_match_the_questionnaire():
    # 64-year-old woman with high blood pressure and diabetes: 3 + 1 + 1 + 1 = 6
    r = kidney_risk(64, "female", True, True, False, False, False, False, False)
    assert r["score"] == 6 and r["positive"] and r["label"] == "HIGH"
    # 45-year-old man, nothing else: 0
    low = kidney_risk(45, "male", False, False, False, False, False, False, False)
    assert low["score"] == 0 and not low["positive"] and low["label"] == "LOW"
    # 72: 4 points from age alone
    assert kidney_risk(72, "male", False, False, False, False, False, False, False)["score"] == 4


def test_scored_unknown_answers_are_shown_not_assumed():
    r = kidney_risk(55, "male", False, False, None, None, None, None, None)
    assert r["score"] == 2 and r["could_reach"] == 7
    assert r["label"] == "MEDIUM" and "not answered" in r["explanation"]
