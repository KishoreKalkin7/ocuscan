import numpy as np
from typing import Dict, Any

class HypertensiveRetinopathyGrader:
    """
    Keith-Wagener-Barker (KWB) Hypertensive Retinopathy Classification Engine.
    Evaluates microvascular systemic hypertensive changes using vessel tortuosity,
    Arteriole-to-Venule Ratio (AVR), bifurcation geometry, and vascular focal narrowing.
      Grade I: Mild Generalized Arteriolar Attenuation / Copper Wiring
      Grade II: Focal Arteriolar Constriction & AV Nicking / Salus Sign
      Grade III: Grade II + Flame Hemorrhages / Cotton Wool Spots / Hard Exudates
      Grade IV: Grade III + Papilledema (Optic Disc Swelling)
    """

    def __init__(self):
        pass

    def grade(self, tortuosity_data: Dict[str, Any], bifurcation_data: Dict[str, Any], lesion_data: Dict[str, Any], disc_data: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Grades Hypertensive Retinopathy stage.
        
        Args:
            tortuosity_data: Tortuosity metrics.
            bifurcation_data: Branching angle & Murray's Law ratios.
            lesion_data: Lesion counts (MAs, HEs, CWS, EXs).
            disc_data: Optic disc metrics for papilledema detection.
            
        Returns:
            Dict containing KWB Grade (0 to 4), stage description, systemic cardiovascular risk, and ICD-10 code.
        """
        tort_ratio = tortuosity_data.get("mean_arc_to_chord_ratio", 1.0)
        murray_ratio = bifurcation_data.get("mean_murray_law_ratio", 1.0)
        angle_status = bifurcation_data.get("branching_angle_status", "")
        
        he_count = lesion_data.get("hemorrhages_count", 0)
        cws_count = lesion_data.get("cotton_wool_spots_count", 0)
        ex_count = lesion_data.get("hard_exudates_count", 0)

        # Arteriole-to-venule ratio needs arteries and veins to be told apart
        # and their calibres measured. This pipeline does neither, so the
        # ratio is NOT reported. (It used to be computed from tortuosity,
        # which made healthy eyes "Grade II".)
        avr_estimated = None

        # Detect potential Papilledema indicators (optic disc margin blur / elevation)
        disc_swelling = False
        if disc_data and disc_data.get("disc_area_px", 0) > 18000:
            disc_swelling = True

        # KWB Classification Rules
        if he_count > 0 and cws_count > 0 and disc_swelling:
            grade = 4
            urgency_level = 4
            stage = "Grade IV Hypertensive Retinopathy (Malignant Hypertension)"
            icd10 = "H35.034"
            cardio_risk = "CRITICAL / Malignant Hypertensive Crisis. High risk of hypertensive encephalopathy, acute stroke, or renal failure."
            urgency = "EMERGENCY (Immediate ER / ICU evaluation for parenteral BP reduction)"
            recommendation = "Immediate transfer to Emergency Department for controlled systemic blood pressure management."

        elif (he_count >= 2 or cws_count >= 1 or ex_count >= 3) and tort_ratio > 1.15:
            grade = 3
            urgency_level = 3
            stage = "Grade III Hypertensive Retinopathy (Severe Microvascular Damage)"
            icd10 = "H35.033"
            cardio_risk = "HIGH CARDIOVASCULAR RISK. Associated with end-organ hypertensive injury (left ventricular hypertrophy, nephropathy)."
            urgency = "High Risk (Same-day medical evaluation)"
            recommendation = "Same-day internal medicine / cardiology consultation. Antihypertensive therapy adjustment required."

        else:
            grade = 0
            urgency_level = 0
            stage = "No advanced hypertensive retinopathy signs (grades I-II not assessed)"
            icd10 = None
            cardio_risk = ("No haemorrhage/exudate pattern of grade III-IV. Early signs (arteriolar "
                           "narrowing, AV nicking) need measured vessel calibres and are not assessed.")
            urgency = "Routine"
            recommendation = "Use measured blood pressure for hypertension management; routine screening."

        return {
            "kwb_grade": grade,
            "stage_name": stage,
            "kwb_stage_name": stage,
            "estimated_avr_ratio": avr_estimated,
            "avr_note": "Not measured: artery/vein classification is not implemented.",
            "icd10_code": icd10,
            "cardiovascular_risk_summary": cardio_risk,
            "clinical_urgency": urgency,
            "urgency_level": urgency_level,
            "recommendation": recommendation,
            "microvascular_markers": {
                "vessel_tortuosity_ratio": round(tort_ratio, 4),
                "murray_law_ratio": round(murray_ratio, 3),
                "flame_hemorrhages": he_count,
                "cotton_wool_spots": cws_count,
                "papilledema_present": disc_swelling
            }
        }
