"""
Validated systemic risk scores.

Heart and circulation: the 2019 WHO cardiovascular disease risk models
(Kaptoge et al., Lancet Glob Health 2019;7:e1332-45). They give the
10-year risk of a fatal or non-fatal heart attack or stroke for people aged
40 to 80 without known cardiovascular disease, recalibrated to 21 world
regions (South Asia by default). The laboratory model is used when total
cholesterol is known; otherwise the non-laboratory model, which uses BMI.
Ported from the MIT-licensed R package WHORiskCalculator and tested against
the WHO working group's Stata reference results.

Kidney: SCORED (Bang et al., Arch Intern Med 2007;167:374-81), a
questionnaire validated to find people likely to have undiagnosed chronic
kidney disease (eGFR below 60). A score of 4 or more means about a 1 in 5
chance of CKD and calls for a blood test (sensitivity 92%, specificity 68%
in the derivation study).

Neither score uses the retinal photos. They replace the earlier hand-made
"risk-factor burden" points, which had no published basis.
"""
from __future__ import annotations

import csv
import math
import os
from functools import lru_cache
from typing import Any, Dict, List, Optional

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
DEFAULT_REGION = "south_asia"
CHOLESTEROL_MG_PER_MMOL = 38.67

# ---------------------------------------------------------------------------
# WHO 2019 CVD risk models
# ---------------------------------------------------------------------------
_LAB = {
    "mi_chd": {
        "male": dict(age=0.0719227, x=0.2284944, sbp=0.0132183, diabetes=0.6410114, smoking=0.5638109,
                     x_age=-0.0045806, sbp_age=-0.0001576, diabetes_age=-0.0124966, smoking_age=-0.0182545,
                     s0=0.9540108),
        "female": dict(age=0.1020713, x=0.2050377, sbp=0.015823, diabetes=1.070358, smoking=1.053223,
                       x_age=-0.0051932, sbp_age=-0.0001378, diabetes_age=-0.0234174, smoking_age=-0.0332666,
                       s0=0.9894159),
    },
    "stroke": {
        "male": dict(age=0.0986578, x=0.029526, sbp=0.0222629, diabetes=0.6268712, smoking=0.4981217,
                     x_age=0.00142, sbp_age=-0.0004147, diabetes_age=-0.026302, smoking_age=-0.0150561,
                     s0=0.9849257),
        "female": dict(age=0.1056632, x=0.0257782, sbp=0.0206278, diabetes=0.8581998, smoking=0.7443627,
                       x_age=-0.0021387, sbp_age=-0.0004897, diabetes_age=-0.0209826, smoking_age=-0.0200822,
                       s0=0.9890569),
    },
}

_NONLAB = {
    "mi_chd": {
        "male": dict(age=0.073593, x=0.0337219, sbp=0.0133937, smoking=0.5954767,
                     x_age=-0.0010432, sbp_age=-0.0001837, smoking_age=-0.0200831, s0=0.9544258),
        "female": dict(age=0.1049418, x=0.0257616, sbp=0.016726, smoking=1.093132,
                       x_age=-0.0006537, sbp_age=-0.0001966, smoking_age=-0.0343739, s0=0.9887124),
    },
    "stroke": {
        "male": dict(age=0.097674, x=0.0159518, sbp=0.0227294, smoking=0.4999862,
                     x_age=-0.0003516, sbp_age=-0.0004374, smoking_age=-0.0153895, s0=0.9848260),
        "female": dict(age=0.1046105, x=0.0036406, sbp=0.0216741, smoking=0.7399405,
                       x_age=-0.0000129, sbp_age=-0.0005311, smoking_age=-0.0203997, s0=0.9885706),
    },
}

# WHO risk chart bands
WHO_BANDS = [(0.05, "below 5%"), (0.10, "5% to below 10%"), (0.20, "10% to below 20%"),
             (0.30, "20% to below 30%"), (float("inf"), "30% or more")]


@lru_cache(maxsize=1)
def _calibration() -> Dict[tuple, Dict[str, float]]:
    table = {}
    with open(os.path.join(DATA_DIR, "who_cvd_calibration.csv"), newline="") as f:
        for row in csv.DictReader(f):
            key = (row["level"], row["code"], row["sex"], int(row["year"]))
            table[key] = {k: float(v) for k, v in row.items() if k not in ("level", "code", "sex", "year")}
    return table


@lru_cache(maxsize=1)
def country_regions() -> Dict[str, str]:
    """ISO3 country code to WHO/GBD region, as used by the WHO risk charts."""
    import json
    with open(os.path.join(DATA_DIR, "who_country_regions.json")) as f:
        return json.load(f)


def who_regions() -> List[str]:
    return sorted({k[1] for k in _calibration() if k[0] == "region"})


def _calibration_year(year: int) -> int:
    if not 1990 <= year <= 2017:
        raise ValueError("year must be between 1990 and 2017 (GBD 2017 recalibration)")
    return 5 * (year // 5) if year <= 2015 else year


def _uncalibrated(coefs: Dict[str, float], age_c: float, sbp_c: float, x_c: float,
                  smoking: bool, diabetes: Optional[bool]) -> float:
    smk = 1.0 if smoking else 0.0
    lp = (coefs["age"] * age_c + coefs["x"] * x_c + coefs["sbp"] * sbp_c + coefs["smoking"] * smk
          + coefs["x_age"] * x_c * age_c + coefs["sbp_age"] * sbp_c * age_c + coefs["smoking_age"] * smk * age_c)
    if diabetes is not None:
        dm = 1.0 if diabetes else 0.0
        lp += coefs["diabetes"] * dm + coefs["diabetes_age"] * dm * age_c
    return 1.0 - coefs["s0"] ** math.exp(lp)


def _recalibrate(risk: float, cons: float, slope: float) -> float:
    return 1.0 - math.exp(-math.exp(cons + slope * math.log(-math.log(1.0 - risk))))


def who_cvd_risk_raw(age: float, sex: str, sbp: float, smoking: bool, *, bmi: Optional[float] = None,
                     cholesterol_mmol: Optional[float] = None, diabetes: Optional[bool] = None,
                     region: str = DEFAULT_REGION, country: Optional[str] = None, year: int = 2017,
                     recalibration: str = "region") -> float:
    """
    10-year risk (0-1) of fatal or non-fatal myocardial infarction or stroke.
    With cholesterol (and diabetes) the laboratory model is used, otherwise
    the non-laboratory model with BMI. ``country`` (ISO3) selects the
    country-level recalibration when available, else the region's.
    """
    sex = sex.lower()
    if sex not in ("male", "female"):
        raise ValueError("sex must be 'male' or 'female'")
    lab = cholesterol_mmol is not None
    if lab and diabetes is None:
        raise ValueError("the laboratory model needs diabetes status")
    if not lab and bmi is None:
        raise ValueError("the non-laboratory model needs BMI")
    coefs, model = (_LAB, "lab") if lab else (_NONLAB, "nonlab")
    age_c, sbp_c = age - 60.0, sbp - 120.0
    x_c = (cholesterol_mmol - 6.0) if lab else (bmi - 25.0)
    dm = diabetes if lab else None
    p_chd = _uncalibrated(coefs["mi_chd"][sex], age_c, sbp_c, x_c, smoking, dm)
    p_stroke = _uncalibrated(coefs["stroke"][sex], age_c, sbp_c, x_c, smoking, dm)

    table = _calibration()
    cy = _calibration_year(year)
    cal = None
    if country:
        region = country_regions().get(country.upper(), region)
        if recalibration == "country":
            cal = table.get(("country", country.upper(), sex, cy))
    if cal is None:
        cal = table.get(("region", region, sex, cy))
    if cal is None:
        raise ValueError(f"unknown WHO region {region!r}")
    p_chd = _recalibrate(p_chd, cal[f"{model}_chd_cons"], cal[f"{model}_chd_slope"])
    p_stroke = _recalibrate(p_stroke, cal[f"{model}_stroke_cons"], cal[f"{model}_stroke_slope"])
    return 1.0 - (1.0 - p_chd) * (1.0 - p_stroke)


def _band(risk: float) -> str:
    for upper, label in WHO_BANDS:
        if risk < upper:
            return label
    return WHO_BANDS[-1][1]


def _tone(risk: float) -> str:
    return "HIGH" if risk >= 0.20 else "MEDIUM" if risk >= 0.10 else "LOW"


def heart_risk(age: Optional[int], sex: Optional[str], sbp: Optional[int], smoking: Optional[str],
               bmi: Optional[float], cholesterol_mg_dl: Optional[float], diabetes: Optional[bool],
               cvd_history: Optional[bool], region: Optional[str] = None,
               country: Optional[str] = None) -> Dict[str, Any]:
    """WHO 10-year cardiovascular risk for the report, with what it needs and its limits."""
    region = region or os.environ.get("OCUSCAN_WHO_REGION", DEFAULT_REGION)
    country = country or os.environ.get("OCUSCAN_WHO_COUNTRY") or None
    region_name = region.replace("_", " ").title()
    out: Dict[str, Any] = {
        "method": "WHO 2019 cardiovascular risk model",
        "method_reference": "Kaptoge et al., Lancet Global Health 2019; recalibrated for " + region_name,
        "outcome": "10-year risk of a fatal or non-fatal heart attack or stroke",
        "score": None, "percent": None, "label": None, "band": None,
        "applicable": True, "missing_inputs": [], "inputs_used": [], "notes": [],
    }

    if cvd_history:
        out.update(applicable=False, label="HIGH", explanation=(
            "A previous heart attack or stroke puts this patient at high risk already. Risk equations "
            "are for people without cardiovascular disease, so no estimate is made."))
        return out

    missing = []
    if age is None:
        missing.append("age")
    if sbp is None:
        missing.append("blood pressure")
    if not smoking:
        missing.append("smoking status")
    lab = cholesterol_mg_dl is not None
    if not lab and bmi is None:
        missing.append("height and weight (or total cholesterol)")
    if sex not in ("male", "female", "other"):
        missing.append("sex")
    if missing:
        out.update(applicable=False, missing_inputs=missing,
                   explanation="Not calculated: " + ", ".join(missing) + " needed.")
        return out

    if not 40 <= age <= 80:
        out.update(applicable=False, explanation=(
            f"Not calculated: the WHO model covers ages 40 to 80 (this patient is {age})."))
        return out

    chol_mmol = cholesterol_mg_dl / CHOLESTEROL_MG_PER_MMOL if lab else None
    kwargs = dict(bmi=None if lab else bmi, cholesterol_mmol=chol_mmol,
                  diabetes=bool(diabetes) if lab else None, region=region, country=country)
    current_smoker = smoking == "current"
    sexes = ["male", "female"] if sex == "other" else [sex]
    risks = [who_cvd_risk_raw(age, s, sbp, current_smoker, **kwargs) for s in sexes]
    risk = max(risks)

    out["inputs_used"] = ["age", "sex", "systolic blood pressure", "current smoking"] + (
        ["total cholesterol", "diabetes"] if lab else ["BMI"])
    out["model"] = "laboratory" if lab else "non-laboratory"
    out.update(score=round(risk * 100, 1), percent=round(risk * 100, 1), label=_tone(risk), band=_band(risk))
    if len(risks) == 2:
        lo, hi = sorted(risks)
        out["range_percent"] = [round(lo * 100, 1), round(hi * 100, 1)]
        out["notes"].append(f"The model is sex-specific; shown is the higher of the female ({risks[1] * 100:.1f}%) "
                            f"and male ({risks[0] * 100:.1f}%) estimates.")
    if not lab and diabetes:
        out["notes"].append("The non-laboratory model leaves out diabetes and underestimates risk in people "
                            "with diabetes. Add total cholesterol to use the laboratory model, which includes it.")
    if risk >= 0.20:
        action = "High risk. The WHO advises lifestyle advice plus blood pressure and cholesterol treatment."
    elif risk >= 0.10:
        action = "Moderate risk. Lifestyle advice; consider treatment and review the risk factors."
    else:
        action = "Low risk. Lifestyle advice and reassess at the next routine check."
    if not lab and risk >= 0.10:
        action += " Check cholesterol to refine the estimate."
    out["explanation"] = (f"{out['percent']:.1f}% chance of a heart attack or stroke in the next 10 years "
                          f"({out['band']}). {action}")
    return out


# ---------------------------------------------------------------------------
# SCORED: screening for occult renal disease
# ---------------------------------------------------------------------------
SCORED_THRESHOLD = 4


def kidney_risk(age: Optional[int], sex: Optional[str], hypertension: Optional[bool], diabetes: Optional[bool],
                anaemia: Optional[bool], cvd_history: Optional[bool], heart_failure: Optional[bool],
                leg_circulation: Optional[bool], proteinuria: Optional[bool]) -> Dict[str, Any]:
    """
    SCORED points. Unknown answers score zero, as the questionnaire says, and
    the highest score they could add is reported so the uncertainty is visible.
    """
    items: List[Dict[str, Any]] = []

    def add(label, points, answer):
        items.append({"factor": label, "points": points if answer else 0,
                      "possible": points, "answer": None if answer is None else bool(answer)})

    if age is None:
        add("Age", 4, None)
    elif age >= 70:
        add(f"Age {age} (70 or older)", 4, True)
    elif age >= 60:
        add(f"Age {age} (60 to 69)", 3, True)
    elif age >= 50:
        add(f"Age {age} (50 to 59)", 2, True)
    else:
        add(f"Age {age} (under 50)", 0, False)
    add("Female", 1, None if sex not in ("male", "female") else sex == "female")
    add("Anaemia", 1, anaemia)
    add("High blood pressure", 1, hypertension)
    add("Diabetes", 1, diabetes)
    add("Heart attack or stroke", 1, cvd_history)
    add("Heart failure", 1, heart_failure)
    add("Circulation problems in the legs", 1, leg_circulation)
    add("Protein in the urine", 1, proteinuria)

    score = sum(i["points"] for i in items)
    unknown = [i for i in items if i["answer"] is None]
    could_add = sum(i["possible"] for i in unknown)
    positive = score >= SCORED_THRESHOLD
    if positive:
        explanation = (f"SCORED {score} of 12: about a 1 in 5 chance of chronic kidney disease. "
                       "Check kidney function (eGFR from a creatinine blood test) and urine albumin.")
        label = "HIGH"
    elif score + could_add >= SCORED_THRESHOLD:
        explanation = (f"SCORED {score} of 12, but {len(unknown)} question(s) were not answered and could "
                       f"bring it to {score + could_add}. Answer them, or check kidney function.")
        label = "MEDIUM"
    else:
        explanation = (f"SCORED {score} of 12: chronic kidney disease is unlikely now. "
                       "Repeat the questionnaire yearly.")
        label = "LOW"
    return {
        "method": "SCORED questionnaire",
        "method_reference": "Bang et al., Archives of Internal Medicine 2007",
        "outcome": "Likelihood of undiagnosed chronic kidney disease (eGFR below 60) now",
        "score": score, "max_score": 12, "threshold": SCORED_THRESHOLD, "positive": positive,
        "could_reach": score + could_add, "label": label, "applicable": True,
        "factors": [{"factor": i["factor"], "points": i["points"]} for i in items if i["points"] > 0],
        "items": items,
        "missing_inputs": [i["factor"].split(" (")[0].lower() for i in unknown],
        "explanation": explanation,
        "notes": ["Validated in the US (NHANES, ARIC) and adapted for Brazil; not yet validated in "
                  "Indian populations."],
    }
