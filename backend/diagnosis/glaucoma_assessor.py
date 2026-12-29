import numpy as np
from typing import Dict, Any, Optional


class GlaucomaAssessor:
    """
    Glaucoma-suspect screen from optic nerve head measurements.

    A single fundus photo can flag a *suspicious* optic disc for referral;
    it cannot diagnose or stage glaucoma (that needs IOP, visual fields,
    OCT and a clinician). So this returns at most "glaucoma suspect",
    never a glaucoma stage or a treatment plan.

    Thresholds (vertical cup-to-disc ratio, VCDR):
      < 0.6        within normal range
      0.6 - 0.7    borderline cupping (monitor; refer if ISNT also fails)
      >= 0.7       glaucoma suspect (refer)
    VCDR around 0.5 is common in healthy eyes, and the ISNT rule fails in
    a large share of normal discs, so ISNT is only used as supporting
    evidence, not on its own.
    """

    VCDR_BORDERLINE = 0.6
    VCDR_SUSPECT = 0.7

    # ICD-10-CM 7th character for laterality: 1 right, 2 left, 9 unspecified
    _LATERALITY = {"right": "1", "left": "2", "both": "3"}
    ASYMMETRY = 0.2  # vertical CDR difference between eyes that warrants referral

    def __init__(self):
        pass

    @staticmethod
    def _first(data: Dict[str, Any], *keys):
        """Return the first key present (accepts both segmentor and legacy names)."""
        for k in keys:
            if k in data and data[k] is not None:
                return data[k]
        return None

    @staticmethod
    def _isnt_violations(rim: Optional[Dict[str, float]]) -> int:
        """Count broken steps in Inferior >= Superior >= Nasal >= Temporal."""
        if not rim:
            return 0
        order = [rim.get("inferior", 0), rim.get("superior", 0),
                 rim.get("nasal", 0), rim.get("temporal", 0)]
        return sum(1 for a, b in zip(order, order[1:]) if a < b)

    @staticmethod
    def _rim_asymmetry(rim: Optional[Dict[str, float]]) -> float:
        if not rim:
            return 0.0
        vals = list(rim.values())
        return (max(vals) - min(vals)) / max(vals) if max(vals) > 0 else 0.0

    def evaluate(self, optic_disc_data: Dict[str, Any],
                 ai_prob_glaucoma: float = None,
                 eye: str = None) -> Dict[str, Any]:
        """
        Args:
            optic_disc_data: Output dictionary from OpticDiscSegmentor.
            ai_prob_glaucoma: Reserved for a future trained classifier (unused).
            eye: "left" or "right", for the ICD-10 laterality digit.
        """
        # The segmentor returns cdr / vcdr / isnt_compliant / rim_thickness.
        # The old code read cup_to_disc_ratio / vertical_cdr, never found
        # them, and silently used 0.40 for every patient.
        cdr = self._first(optic_disc_data, "cdr", "cup_to_disc_ratio")
        vcdr = self._first(optic_disc_data, "vcdr", "vertical_cdr",
                           "vertical_cup_to_disc_ratio")
        rim = optic_disc_data.get("rim_thickness")
        isnt_compliant = self._first(optic_disc_data, "isnt_compliant",
                                     "isnt_rule_compliant")
        measurable = optic_disc_data.get("cdr_measurable",
                                         cdr is not None and vcdr is not None)
        isnt_viol = self._isnt_violations(rim)
        rim_asymmetry = self._rim_asymmetry(rim)
        lat = self._LATERALITY.get((eye or "").lower(), "9")

        base = {
            "cup_to_disc_ratio": None if cdr is None else round(float(cdr), 3),
            "vertical_cup_to_disc_ratio": None if vcdr is None else round(float(vcdr), 3),
            "isnt_rule_compliant": isnt_compliant,
            "isnt_violations_count": isnt_viol,
            "rim_asymmetry_index": round(rim_asymmetry, 3),
            "rim_thickness": rim,
            # No calibrated model behind this rule, so no confidence number.
            "confidence": None,
            "confidence_note": "Rule-based screen from automated disc/cup measurements; not a calibrated probability.",
            "eye_assessed": eye,
        }

        if not measurable or vcdr is None:
            reason = optic_disc_data.get("failure_reason") or "Optic disc not reliably detected."
            return {**base,
                    "measurable": False,
                    "composite_glaucoma_risk_score": None,
                    "diagnosis_category": "Not assessable",
                    "risk_tier": "Indeterminate",
                    "icd10_code": None,
                    "icd10_note": "No code: optic nerve could not be assessed on this image.",
                    "clinical_urgency": "Image review needed",
                    "urgency_level": 1,
                    "recommendation": f"{reason} Retake the photo or assess the optic nerve clinically."}

        vcdr = float(vcdr)
        # Cut-offs travel with the measurement method: a trained model reports
        # VCDR on its annotators' scale, with thresholds chosen on its training data.
        th = optic_disc_data.get("vcdr_thresholds") or {}
        suspect_at = float(th.get("refer") or self.VCDR_SUSPECT)
        borderline_at = float(th.get("borderline") or self.VCDR_BORDERLINE)
        base["vcdr_thresholds_used"] = {"refer": suspect_at, "borderline": borderline_at}
        # 0-100 score for display/sorting only (VCDR-driven, ISNT supportive)
        score = float(np.clip((vcdr - 0.3) / 0.5 * 80.0, 0, 80)
                      + min(isnt_viol, 2) * 5 + min(rim_asymmetry, 1.0) * 10)
        score = float(np.clip(score, 0, 100))

        if vcdr >= suspect_at:
            category = "Glaucoma suspect (large cup-to-disc ratio)"
            tier = "High Risk"
            icd10 = f"H40.02{lat}"  # open angle with borderline findings, high risk
            urgency, level = "Refer (within 4-6 weeks)", 2
            rec = ("Refer to an ophthalmologist for a glaucoma work-up: intraocular pressure, "
                   "gonioscopy, visual field test and OCT of the nerve fibre layer.")
        elif vcdr >= borderline_at and isnt_viol >= 1:
            category = "Glaucoma suspect (borderline cupping with ISNT rule not followed)"
            tier = "Moderate Risk"
            icd10 = f"H40.01{lat}"  # open angle with borderline findings, low risk
            urgency, level = "Refer (routine, within 3 months)", 2
            rec = ("Routine ophthalmology referral: measure intraocular pressure and obtain a "
                   "baseline visual field and OCT.")
        elif vcdr >= borderline_at:
            category = "Borderline cupping"
            tier = "Low-Moderate Risk"
            icd10 = None
            urgency, level = "Monitor (re-screen in 12 months)", 1
            rec = ("Cupping at the upper end of normal. Re-screen in 12 months, sooner if there "
                   "is a family history of glaucoma or raised eye pressure.")
        else:
            category = "No suspicious cupping"
            tier = "Low Risk"
            icd10 = None
            urgency, level = "Routine", 0
            rec = "Optic disc cupping within the normal range. Routine screening."

        return {**base,
                "measurable": True,
                "composite_glaucoma_risk_score": round(score, 1),
                "diagnosis_category": category,
                "risk_tier": tier,
                "icd10_code": icd10,
                "icd10_note": (None if icd10 else "No code: no glaucoma-suspect finding.")
                              if lat != "9" or icd10 is None
                              else "Eye not specified; laterality digit 9 used.",
                "clinical_urgency": urgency,
                "urgency_level": level,
                "recommendation": rec}

    def combine_eyes(self, left: Dict[str, Any], right: Dict[str, Any]) -> Dict[str, Any]:
        """
        Patient-level glaucoma screen: the more concerning eye, plus a check
        for cup asymmetry between eyes (a vertical CDR difference of 0.2 or
        more is a recognised glaucoma-suspect sign).
        """
        lv, rv = left.get("vertical_cup_to_disc_ratio"), right.get("vertical_cup_to_disc_ratio")
        worse = "left" if left.get("urgency_level", 0) >= right.get("urgency_level", 0) else "right"
        if lv is not None and rv is not None and lv != rv and left.get("urgency_level", 0) == right.get("urgency_level", 0):
            worse = "left" if lv > rv else "right"
        out = dict(left if worse == "left" else right)
        asym = None if (lv is None or rv is None) else round(abs(lv - rv), 3)
        out["vcdr_asymmetry"] = asym
        if asym is not None and asym >= self.ASYMMETRY and out.get("urgency_level", 0) < 2:
            bigger = "left" if lv > rv else "right"
            out.update({
                "diagnosis_category": "Glaucoma suspect (cup asymmetry between eyes)",
                "risk_tier": "Moderate Risk",
                "icd10_code": f"H40.01{self._LATERALITY[bigger]}",
                "icd10_note": None,
                "clinical_urgency": "Refer (routine, within 3 months)",
                "urgency_level": 2,
                "recommendation": (f"Vertical cup-to-disc ratio differs by {asym:.2f} between eyes (larger in the "
                                   f"{bigger} eye). Refer for intraocular pressure, visual field and OCT."),
            })
            worse = bigger
        elif (left.get("icd10_code") and right.get("icd10_code")
              and left["icd10_code"][:-1] == right["icd10_code"][:-1]):
            out["icd10_code"] = left["icd10_code"][:-1] + "3"
        out["worse_eye"] = worse
        out["per_eye"] = {"left": left, "right": right}
        return out
