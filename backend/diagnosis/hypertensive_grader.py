from typing import Any, Dict, Optional


class HypertensiveRetinopathyGrader:
    """
    Hypertensive retinopathy signs, reported against the Keith-Wagener-Barker
    (KWB) scale, limited to what this pipeline can actually measure:

      Grade I   generalised arteriolar narrowing    -> measured AVR (estimate)
      Grade II  focal narrowing, AV nicking         -> NOT detected
      Grade III + haemorrhages, exudates, CWS       -> lesion detector
      Grade IV  + papilloedema (disc swelling)      -> NOT detected

    The old version computed "AVR" from tortuosity and called a disc larger
    than 18,000 px "papilledema"; neither was a measurement. Grades II and IV
    are now reported as not assessable, and grade III findings are flagged
    as a pattern for a clinician to interpret (the same lesions occur in
    diabetic retinopathy).
    """

    AVR_NARROWING = 0.60   # below this, report generalised arteriolar narrowing
    AVR_BORDERLINE = 0.67

    def grade(self, tortuosity_data: Dict[str, Any], bifurcation_data: Dict[str, Any],
              lesion_data: Dict[str, Any], disc_data: Dict[str, Any] = None,
              calibre_data: Dict[str, Any] = None, systolic: Optional[int] = None,
              diastolic: Optional[int] = None, diabetes: Optional[bool] = None) -> Dict[str, Any]:
        calibre_data = calibre_data or {}
        he = int(lesion_data.get("hemorrhages_count", 0))
        cws = int(lesion_data.get("cotton_wool_spots_count", 0))
        ex = int(lesion_data.get("hard_exudates_count", 0))
        avr = calibre_data.get("avr") if calibre_data.get("measurable") else None
        avr_quality = calibre_data.get("quality")
        hypertensive_bp = (systolic is not None and systolic >= 140) or (diastolic is not None and diastolic >= 90)
        lesions_present = he >= 2 or cws >= 1 or ex >= 3

        findings = []
        if avr is None:
            narrowing = None
            findings.append("Arteriole-to-venule ratio not measurable on this image.")
        elif avr < self.AVR_NARROWING:
            narrowing = "narrowing"
            findings.append(f"Estimated AVR {avr:.2f}: generalised arteriolar narrowing.")
        elif avr < self.AVR_BORDERLINE:
            narrowing = "borderline"
            findings.append(f"Estimated AVR {avr:.2f}: borderline.")
        else:
            narrowing = "normal"
            findings.append(f"Estimated AVR {avr:.2f}: within the usual range.")

        if lesions_present:
            grade = 3
            stage = "Haemorrhage / exudate pattern (KWB grade III signs)"
            urgency, level = "Refer (same week if BP is high)", 2
            rec = ("Retinal haemorrhages, exudates or cotton wool spots are present. Check blood pressure today; "
                   "refer for ophthalmology and medical review.")
            if diabetes:
                rec += " In a diabetic patient these lesions may be diabetic retinopathy rather than hypertensive."
            if hypertensive_bp and (he > 0 and cws > 0):
                urgency, level = "Urgent (same-day blood pressure review)", 3
        elif narrowing == "narrowing" and avr_quality == "good":
            grade = 1
            stage = "Generalised arteriolar narrowing (KWB grade I sign)"
            urgency, level = "Monitor (check blood pressure)", 1
            rec = "Arteriolar narrowing estimated from vessel calibres. Measure blood pressure; confirm clinically."
        elif narrowing == "narrowing":
            grade = None
            stage = "Possible arteriolar narrowing (measurement of limited reliability)"
            urgency, level = "Monitor (check blood pressure)", 1
            rec = "Fewer than six vessels of one kind were measured. Measure blood pressure; review the image."
        else:
            grade = 0
            stage = "No hypertensive retinopathy signs detected"
            urgency, level = "Routine", 0
            rec = "No signs detected. Use measured blood pressure for hypertension management."

        icd10 = None
        if grade and grade >= 1 and hypertensive_bp:
            icd10 = "H35.03"  # hypertensive retinopathy (add laterality digit when coding)

        return {
            "kwb_grade": grade,
            "stage_name": stage,
            "kwb_stage_name": stage,
            "estimated_avr_ratio": avr,
            "crae_um": calibre_data.get("crae") if calibre_data.get("unit") == "um" else None,
            "crve_um": calibre_data.get("crve") if calibre_data.get("unit") == "um" else None,
            "avr_quality": avr_quality,
            "avr_note": calibre_data.get("note"),
            "findings": findings,
            "not_assessed": ["Focal arteriolar narrowing and AV nicking (KWB grade II)",
                             "Papilloedema / disc swelling (KWB grade IV)"],
            "icd10_code": icd10,
            "cardiovascular_risk_summary": " ".join(findings),
            "clinical_urgency": urgency,
            "urgency_level": level,
            "recommendation": rec,
            "microvascular_markers": {
                "vessel_tortuosity_ratio": tortuosity_data.get("mean_arc_to_chord_ratio"),
                "murray_law_ratio": bifurcation_data.get("mean_murray_law_ratio"),
                "hemorrhages": he,
                "cotton_wool_spots": cws,
                "hard_exudates": ex,
                "papilledema_assessed": False,
            },
        }
