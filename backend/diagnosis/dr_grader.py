from typing import Dict, Any, Optional


class DiabeticRetinopathyGrader:
    """
    Diabetic retinopathy grade from automated lesion counts, following the
    International Clinical Diabetic Retinopathy (ICDR) severity scale
    (Wilkinson et al., Ophthalmology 2003):

      0  No apparent retinopathy     no abnormalities
      1  Mild NPDR                   microaneurysms only
      2  Moderate NPDR               more than just microaneurysms, but less
                                     than severe NPDR
      3  Severe NPDR                 4-2-1 rule: >20 intraretinal haemorrhages
                                     in each of 4 quadrants, OR venous beading
                                     in 2+ quadrants, OR IRMA in 1+ quadrant
      4  Proliferative DR            neovascularisation or vitreous /
                                     pre-retinal haemorrhage

    What a single photo + this detector can and cannot do:
      * Venous beading, IRMA and neovascularisation are not detected, so
        grade 4 is never assigned automatically, and severe NPDR is judged
        on haemorrhages only. The output says so.
      * The 4-2-1 haemorrhage criterion is defined on 7-field photography.
        On a single 45-degree field we use a proxy: haemorrhages present in
        all 4 quadrants with at least SEVERE_HE_TOTAL in total (or, when no
        quadrant breakdown is supplied, the total alone).
      * Macular oedema is not assessed; exudates near the fovea are flagged
        for clinical review.

    The old version added weighted lesion counts into a score, which made
    60 microaneurysms "proliferative" and 25 haemorrhages "moderate".
    Grades now come from lesion *types*, as in the clinical scale, and
    vessel tortuosity / fractal dimension no longer change the grade.
    """

    SEVERE_HE_TOTAL = 20

    # ICD-10-CM 7th character: 1 right eye, 2 left eye, 9 unspecified
    _LATERALITY = {"right": "1", "left": "2"}
    _DM_PREFIX = {"type1": "E10", "type2": "E11"}
    # 4th/5th characters by ICDR grade, "without macular edema"
    _DR_CODES = {1: ".329", 2: ".339", 3: ".349", 4: ".359"}

    def __init__(self):
        pass

    def grade(self, lesion_data: Dict[str, Any], morph_data: Dict[str, Any] = None,
              ai_prob_dr: float = None, diabetes: Optional[bool] = None,
              diabetes_type: Optional[str] = None, eye: Optional[str] = None) -> Dict[str, Any]:
        """
        Args:
            lesion_data: Output dictionary from LesionDetector.
            morph_data: Vascular morphometrics (reported only, not used to grade).
            ai_prob_dr: Reserved for a future trained DR classifier (unused).
            diabetes: Whether the patient is recorded as diabetic.
            diabetes_type: "type1", "type2" or None/"unknown".
            eye: "left" or "right" (ICD-10 laterality).
        """
        ma = int(lesion_data.get("microaneurysms_count", 0))
        he = int(lesion_data.get("hemorrhages_count", 0))
        ex = int(lesion_data.get("hard_exudates_count", 0))
        cws = int(lesion_data.get("cotton_wool_spots_count", 0))
        he_quads = lesion_data.get("quadrants_with_hemorrhages")
        ex_near_fovea = int(lesion_data.get("hard_exudates_within_1dd_of_fovea", 0))

        # ---- ICDR grade from lesion types -------------------------------
        if he_quads is None:
            severe = he >= self.SEVERE_HE_TOTAL
            severe_basis = f"{he} haemorrhages (no quadrant breakdown available)"
        else:
            severe = he >= self.SEVERE_HE_TOTAL and he_quads >= 4
            severe_basis = f"{he} haemorrhages across {he_quads} quadrant(s)"

        if severe:
            grade = 3
            basis = f"4-2-1 haemorrhage criterion met (single-field proxy): {severe_basis}."
        elif he > 0 or ex > 0 or cws > 0:
            grade = 2
            found = [f"{n} {t}" for n, t in [(he, "haemorrhage(s)"), (ex, "hard exudate(s)"),
                                              (cws, "cotton wool spot(s)")] if n]
            basis = "Lesions other than microaneurysms present: " + ", ".join(found) + "."
        elif ma > 0:
            grade = 1
            basis = f"Microaneurysms only ({ma})."
        else:
            grade = 0
            basis = "No retinopathy lesions detected."

        possible_dme = ex_near_fovea > 0

        names = {0: "No apparent retinopathy",
                 1: "Mild non-proliferative diabetic retinopathy (NPDR)",
                 2: "Moderate non-proliferative diabetic retinopathy (NPDR)",
                 3: "Severe non-proliferative diabetic retinopathy (NPDR)"}
        if diabetes is False and grade > 0:
            # ICDR is a diabetic scale; for a non-diabetic patient describe
            # the pattern without labelling it diabetic retinopathy.
            stage = (f"Retinopathy findings ({names[grade].split(' (')[0].replace('diabetic ', '')} pattern) "
                     "in a patient not recorded as diabetic")
        else:
            stage = names[grade]

        # ---- Follow-up (ICO 2017 guideline intervals) -------------------
        if grade == 0:
            urgency, level = "Routine (re-screen in 12 months)", 0
            rec = "No retinopathy detected. Re-screen in 12 months."
        elif grade == 1:
            urgency, level = "Monitor (re-screen in 12 months)", 1
            rec = "Microaneurysms only. Re-screen in 12 months; optimise glucose, blood pressure and lipids."
        elif grade == 2:
            urgency, level = "Refer (ophthalmology within 3-6 months)", 2
            rec = "Refer for ophthalmology review within 3-6 months."
        else:
            urgency, level = "Urgent referral (retina specialist within 4 weeks)", 3
            rec = ("Urgent retina referral. Severe NPDR carries a high risk of progression; "
                   "proliferative disease cannot be excluded from this image.")
        if possible_dme:
            rec += (f" {ex_near_fovea} hard exudate(s) within one disc diameter of the fovea: "
                    "examine for diabetic macular oedema (OCT).")
            if level < 2:
                urgency, level = "Refer (possible macular oedema)", 2
        if diabetes is False and grade > 0:
            rec += " Patient is not recorded as diabetic: consider hypertensive or other retinal vascular causes, and check HbA1c."

        icd10, icd_note = self._icd10(grade, diabetes, diabetes_type, eye)

        morph_data = morph_data or {}
        return {
            "dr_grade": grade,
            "grading_scale": "International Clinical Diabetic Retinopathy (ICDR)",
            "dr_stage_name": stage,
            "grading_basis": basis,
            "icd10_code": icd10,
            "icd10_note": icd_note,
            # Count-weighted score kept only for sorting/display; it does not set the grade.
            "risk_score_numeric": round(ma * 1.0 + he * 4.0 + ex * 3.0 + cws * 6.0, 1),
            # No calibrated model sits behind this rule-based grade, so no number is invented.
            "confidence": None,
            "confidence_note": "Rule-based grade from automated lesion counts; not a calibrated probability.",
            "possible_macular_edema": possible_dme,
            "clinical_urgency": urgency,
            "urgency_level": level,
            "management_recommendation": rec,
            "recommendation": rec,
            "limitations": [
                "Neovascularisation, venous beading and IRMA are not detected: proliferative DR cannot be excluded.",
                "Diabetic macular oedema is not assessed.",
                "Single-field photo: the 4-2-1 rule is approximated.",
            ],
            "lesion_breakdown": {
                "microaneurysms": ma,
                "hemorrhages": he,
                "hard_exudates": ex,
                "cotton_wool_spots": cws,
            },
            "vascular_context": {
                "tortuosity_score": morph_data.get("tortuosity_score"),
                "fractal_dimension": morph_data.get("fractal_dimension"),
            },
        }

    def _icd10(self, grade: int, diabetes: Optional[bool], diabetes_type: Optional[str],
               eye: Optional[str]):
        """
        Suggested ICD-10-CM code. Diabetic retinopathy codes (E10/E11.3x)
        are only given to patients recorded as diabetic, with a known type.
        """
        lat = self._LATERALITY.get((eye or "").lower(), "9")
        if grade == 0:
            return None, "No retinopathy: no retinopathy code."
        if diabetes is not True:
            # Not recorded as diabetic: unspecified background retinopathy
            return "H35.00", "Background retinopathy, unspecified (patient not recorded as diabetic)."
        prefix = self._DM_PREFIX.get((diabetes_type or "").lower())
        if prefix is None:
            return None, "Diabetes type not recorded: E10 (type 1) or E11 (type 2) code cannot be chosen."
        code = f"{prefix}{self._DR_CODES[grade]}{lat}"
        note = "Suggested code assumes no macular oedema (not assessed); confirm clinically."
        if lat == "9":
            note += " Eye not specified (laterality 9)."
        return code, note
