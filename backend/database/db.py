import sqlite3
import json
import os
from datetime import datetime

DB_DIR = os.path.dirname(os.path.abspath(__file__))
DB_FILE = os.path.join(DB_DIR, "ocuscan.db")


def get_db_connection():
    """Establish and return an SQLite connection with Row factory."""
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create clinical tables if they don't already exist and seed initial demo data."""
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS diagnostic_reports (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        patient_id TEXT NOT NULL,
        timestamp TEXT NOT NULL,
        age INTEGER,
        gender TEXT,
        blood_pressure TEXT,
        height REAL,
        weight REAL,
        smoking TEXT,
        alcohol TEXT,
        diabetes INTEGER,
        family_history INTEGER,
        overall_status TEXT,
        triage_badge TEXT,
        dr_grade INTEGER,
        dr_stage_name TEXT,
        dr_urgency TEXT,
        glaucoma_category TEXT,
        glaucoma_cdr REAL,
        glaucoma_vcdr REAL,
        glaucoma_isnt_compliant INTEGER,
        glaucoma_urgency TEXT,
        htn_grade INTEGER,
        htn_stage_name TEXT,
        htn_avr REAL,
        htn_urgency TEXT,
        heart_risk_score REAL,
        heart_risk_label TEXT,
        kidney_risk_score REAL,
        kidney_risk_label TEXT,
        total_lesions INTEGER,
        fractal_dimension REAL,
        mean_tortuosity REAL,
        full_report_json TEXT NOT NULL
    );
    """)

    # Check if empty, and seed sample cases so the doctor/clinician has clinical history immediately
    cursor.execute("SELECT COUNT(*) AS cnt FROM diagnostic_reports")
    row = cursor.fetchone()
    if row["cnt"] == 0:
        seed_demo_cases(cursor)

    conn.commit()
    conn.close()
    print(f"[DATABASE] Initialized SQLite database at {DB_FILE}")


def seed_demo_cases(cursor):
    """Seed sample clinical patient records for demonstration."""
    sample_cases = [
        {
            "patient_id": "OCU-2026-8841",
            "timestamp": "2026-10-17 14:15:00",
            "age": 62,
            "gender": "male",
            "blood_pressure": "148/92",
            "height": 172.0,
            "weight": 86.0,
            "smoking": "former",
            "alcohol": "occasional",
            "diabetes": 1,
            "family_history": 1,
            "overall_status": "PRIORITY CLINICAL EVALUATION",
            "triage_badge": "HIGH PRIORITY",
            "dr_grade": 2,
            "dr_stage_name": "Moderate NPDR",
            "dr_urgency": "Elevated (3-6 Months)",
            "glaucoma_category": "Glaucoma Suspect (Physiological Cupping)",
            "glaucoma_cdr": 0.54,
            "glaucoma_vcdr": 0.58,
            "glaucoma_isnt_compliant": 0,
            "glaucoma_urgency": "Moderate Priority",
            "htn_grade": 2,
            "htn_stage_name": "Grade II Hypertensive Retinopathy",
            "htn_avr": 0.58,
            "htn_urgency": "Moderate (1-2 weeks)",
            "heart_risk_score": 68.4,
            "heart_risk_label": "HIGH",
            "kidney_risk_score": 54.2,
            "kidney_risk_label": "MEDIUM",
            "total_lesions": 14,
            "fractal_dimension": 1.372,
            "mean_tortuosity": 1.134,
            "summary": "Moderate NPDR with arteriolar narrowing and elevated 10-year CVD stress."
        },
        {
            "patient_id": "OCU-2026-7203",
            "timestamp": "2026-10-16 11:30:00",
            "age": 45,
            "gender": "female",
            "blood_pressure": "122/78",
            "height": 164.0,
            "weight": 61.0,
            "smoking": "never",
            "alcohol": "never",
            "diabetes": 0,
            "family_history": 0,
            "overall_status": "ROUTINE ANNUAL SCREENING",
            "triage_badge": "NORMAL",
            "dr_grade": 0,
            "dr_stage_name": "No Retinopathy Detected",
            "dr_urgency": "Routine",
            "glaucoma_category": "Normal Optic Nerve Head",
            "glaucoma_cdr": 0.36,
            "glaucoma_vcdr": 0.38,
            "glaucoma_isnt_compliant": 1,
            "glaucoma_urgency": "Routine",
            "htn_grade": 0,
            "htn_stage_name": "No Hypertensive Changes",
            "htn_avr": 0.71,
            "htn_urgency": "Routine",
            "heart_risk_score": 18.2,
            "heart_risk_label": "LOW",
            "kidney_risk_score": 14.5,
            "kidney_risk_label": "LOW",
            "total_lesions": 0,
            "fractal_dimension": 1.458,
            "mean_tortuosity": 1.042,
            "summary": "Healthy retinal microvasculature with normal optic disc margins."
        },
        {
            "patient_id": "OCU-2026-3914",
            "timestamp": "2026-10-15 09:45:00",
            "age": 70,
            "gender": "male",
            "blood_pressure": "164/98",
            "height": 168.0,
            "weight": 80.0,
            "smoking": "current",
            "alcohol": "frequent",
            "diabetes": 1,
            "family_history": 1,
            "overall_status": "CRITICAL / EMERGENCY ACTION",
            "triage_badge": "CRITICAL",
            "dr_grade": 3,
            "dr_stage_name": "Severe NPDR (4-2-1 Rule Met)",
            "dr_urgency": "Urgent (Within 1 Month)",
            "glaucoma_category": "Probable Glaucoma (Significant Thinning)",
            "glaucoma_cdr": 0.68,
            "glaucoma_vcdr": 0.72,
            "glaucoma_isnt_compliant": 0,
            "glaucoma_urgency": "Urgent (1-2 Weeks)",
            "htn_grade": 3,
            "htn_stage_name": "Grade III Hypertensive Retinopathy",
            "htn_avr": 0.49,
            "htn_urgency": "Prompt (24-48 hours)",
            "heart_risk_score": 88.7,
            "heart_risk_label": "CRITICAL",
            "kidney_risk_score": 79.1,
            "kidney_risk_label": "HIGH",
            "total_lesions": 38,
            "fractal_dimension": 1.315,
            "mean_tortuosity": 1.189,
            "summary": "Severe diabetic microangiopathy, marked AV nicking, and high systemic risk."
        }
    ]

    for case in sample_cases:
        # Construct standard payload JSON so clicking them in the UI works immediately
        demo_payload = {
            "triage_summary": {
                "overall_status": case["overall_status"],
                "badge": case["triage_badge"],
                "timestamp": case["timestamp"]
            },
            "systemic_risk": {
                "heart_risk": {
                    "score": case["heart_risk_score"],
                    "label": case["heart_risk_label"],
                    "explanation": f"Calculated 10-year microvascular stress index based on caliber variation and EHR covariates."
                },
                "kidney_risk": {
                    "score": case["kidney_risk_score"],
                    "label": case["kidney_risk_label"],
                    "explanation": f"Microvascular rarefaction assessment correlates with renal filtration benchmark."
                }
            },
            "ophthalmic_diagnoses": {
                "diabetic_retinopathy": {
                    "dr_grade": case["dr_grade"],
                    "dr_stage_name": case["dr_stage_name"],
                    "clinical_urgency": case["dr_urgency"],
                    "recommendation": "Specialist referral and monitoring according to ETDRS protocol.",
                    "icd10_code": f"E11.3{case['dr_grade']}"
                },
                "glaucoma": {
                    "diagnosis_category": case["glaucoma_category"],
                    "cup_to_disc_ratio": case["glaucoma_cdr"],
                    "vertical_cup_to_disc_ratio": case["glaucoma_vcdr"],
                    "isnt_rule_compliant": bool(case["glaucoma_isnt_compliant"]),
                    "clinical_urgency": case["glaucoma_urgency"],
                    "recommendation": "RNFL OCT and automated perimetry assessment.",
                    "icd10_code": "H40.01"
                },
                "hypertensive_retinopathy": {
                    "kwb_grade": case["htn_grade"],
                    "stage_name": case["htn_stage_name"],
                    "estimated_avr_ratio": case["htn_avr"],
                    "clinical_urgency": case["htn_urgency"],
                    "recommendation": "Ambulatory blood pressure monitoring and systemic cardiovascular workup.",
                    "icd10_code": f"H35.03{case['htn_grade']}"
                }
            },
            "biomarkers": [
                {
                    "parameter": "Cup-to-Disc Ratio (CDR)",
                    "category": "Glaucoma Biomarker",
                    "value": str(case["glaucoma_cdr"]),
                    "reference_range": "< 0.50",
                    "status": "Elevated" if case["glaucoma_cdr"] >= 0.5 else "Normal",
                    "significance": "Optic nerve cupping and loss of neuroretinal rim tissue"
                },
                {
                    "parameter": "Arteriole-to-Venule Ratio (AVR)",
                    "category": "Hypertension & Stroke Biomarker",
                    "value": str(case["htn_avr"]),
                    "reference_range": "0.67 - 0.75",
                    "status": "Severe Attenuation" if case["htn_avr"] < 0.55 else ("Moderate Narrowing" if case["htn_avr"] < 0.65 else "Normal"),
                    "significance": "Generalized retinal arteriolar narrowing"
                },
                {
                    "parameter": "Vascular Fractal Dimension (Df)",
                    "category": "Microvascular Complexity",
                    "value": str(case["fractal_dimension"]),
                    "reference_range": "1.40 - 1.50",
                    "status": "Vascular Sparse" if case["fractal_dimension"] < 1.38 else "Normal Complexity",
                    "significance": "Box-counting branching complexity"
                },
                {
                    "parameter": "Mean Vessel Tortuosity",
                    "category": "Hemodynamic Stress",
                    "value": str(case["mean_tortuosity"]),
                    "reference_range": "< 1.12",
                    "status": "Elevated Curvature" if case["mean_tortuosity"] >= 1.12 else "Normal",
                    "significance": "Hydrostatic pressure and vascular twisting"
                },
                {
                    "parameter": "Total Retinal Lesions",
                    "category": "Diabetic & Vascular Pathology",
                    "value": f"{case['total_lesions']} detected",
                    "reference_range": "0 lesions",
                    "status": "Pathological" if case["total_lesions"] > 0 else "Clear",
                    "significance": "Microaneurysms, hemorrhages, and exudates"
                }
            ],
            "metadata": {
                "patientId": case["patient_id"],
                "age": case["age"],
                "gender": case["gender"],
                "smoking": case["smoking"],
                "alcohol": case["alcohol"],
                "family_history": bool(case["family_history"]),
                "diabetes": bool(case["diabetes"]),
                "height": case["height"],
                "weight": case["weight"],
                "blood_pressure": case["blood_pressure"]
            }
        }

        cursor.execute("""
        INSERT INTO diagnostic_reports (
            patient_id, timestamp, age, gender, blood_pressure, height, weight,
            smoking, alcohol, diabetes, family_history, overall_status, triage_badge,
            dr_grade, dr_stage_name, dr_urgency,
            glaucoma_category, glaucoma_cdr, glaucoma_vcdr, glaucoma_isnt_compliant, glaucoma_urgency,
            htn_grade, htn_stage_name, htn_avr, htn_urgency,
            heart_risk_score, heart_risk_label, kidney_risk_score, kidney_risk_label,
            total_lesions, fractal_dimension, mean_tortuosity, full_report_json
        ) VALUES (
            ?, ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?, ?
        )
        """, (
            case["patient_id"], case["timestamp"], case["age"], case["gender"], case["blood_pressure"], case["height"], case["weight"],
            case["smoking"], case["alcohol"], case["diabetes"], case["family_history"], case["overall_status"], case["triage_badge"],
            case["dr_grade"], case["dr_stage_name"], case["dr_urgency"],
            case["glaucoma_category"], case["glaucoma_cdr"], case["glaucoma_vcdr"], case["glaucoma_isnt_compliant"], case["glaucoma_urgency"],
            case["htn_grade"], case["htn_stage_name"], case["htn_avr"], case["htn_urgency"],
            case["heart_risk_score"], case["heart_risk_label"], case["kidney_risk_score"], case["kidney_risk_label"],
            case["total_lesions"], case["fractal_dimension"], case["mean_tortuosity"], json.dumps(demo_payload)
        ))


def save_diagnostic_report(payload):
    """Save a newly computed diagnostic report into SQLite."""
    conn = get_db_connection()
    cursor = conn.cursor()

    metadata = payload.get("metadata", {})
    triage = payload.get("triage_summary", {})
    dr = payload.get("ophthalmic_diagnoses", {}).get("diabetic_retinopathy", {})
    glaucoma = payload.get("ophthalmic_diagnoses", {}).get("glaucoma", {})
    htn = payload.get("ophthalmic_diagnoses", {}).get("hypertensive_retinopathy", {})
    sys_risk = payload.get("systemic_risk", {})
    heart = sys_risk.get("heart_risk", {})
    kidney = sys_risk.get("kidney_risk", {})
    lesions = payload.get("lesion_breakdown", {})

    patient_id = metadata.get("patientId") or f"OCU-2026-{datetime.now().strftime('%M%S')}"
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Extract biomarker values
    # Store NULL when the disc could not be measured; never a made-up 0.40
    cdr = glaucoma.get("cup_to_disc_ratio")
    vcdr = glaucoma.get("vertical_cup_to_disc_ratio")
    avr = htn.get("estimated_avr_ratio")
    fractal = 1.42
    tortuosity = 1.05

    for bm in payload.get("biomarkers", []):
        param = bm.get("parameter", "")
        try:
            if "Fractal" in param:
                fractal = float(bm.get("value", 1.42))
            elif "Tortuosity" in param:
                tortuosity = float(bm.get("value", 1.05))
        except (ValueError, TypeError):
            pass

    cursor.execute("""
    INSERT INTO diagnostic_reports (
        patient_id, timestamp, age, gender, blood_pressure, height, weight,
        smoking, alcohol, diabetes, family_history, overall_status, triage_badge,
        dr_grade, dr_stage_name, dr_urgency,
        glaucoma_category, glaucoma_cdr, glaucoma_vcdr, glaucoma_isnt_compliant, glaucoma_urgency,
        htn_grade, htn_stage_name, htn_avr, htn_urgency,
        heart_risk_score, heart_risk_label, kidney_risk_score, kidney_risk_label,
        total_lesions, fractal_dimension, mean_tortuosity, full_report_json
    ) VALUES (
        ?, ?, ?, ?, ?, ?, ?,
        ?, ?, ?, ?, ?, ?,
        ?, ?, ?,
        ?, ?, ?, ?, ?,
        ?, ?, ?, ?,
        ?, ?, ?, ?,
        ?, ?, ?, ?
    )
    """, (
        patient_id, timestamp, metadata.get("age"), metadata.get("gender"), metadata.get("blood_pressure"),
        metadata.get("height"), metadata.get("weight"), metadata.get("smoking"), metadata.get("alcohol"),
        1 if metadata.get("diabetes") else 0, 1 if metadata.get("family_history") else 0,
        triage.get("overall_status", "ROUTINE SCREENING"), triage.get("badge", "NORMAL"),
        dr.get("dr_grade", 0), dr.get("dr_stage_name", "No DR"), dr.get("clinical_urgency", "Routine"),
        glaucoma.get("diagnosis_category", "Normal"), cdr, vcdr, 1 if glaucoma.get("isnt_rule_compliant") else 0, glaucoma.get("clinical_urgency", "Routine"),
        htn.get("kwb_grade", 0), htn.get("stage_name", "No HTN"), avr, htn.get("clinical_urgency", "Routine"),
        heart.get("score", 0.0), heart.get("label", "LOW"), kidney.get("score", 0.0), kidney.get("label", "LOW"),
        lesions.get("total_lesion_count", 0), fractal, tortuosity, json.dumps(payload)
    ))

    inserted_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return inserted_id


def get_all_reports(search_query=None):
    """Retrieve list of diagnostic reports for dashboard table view."""
    conn = get_db_connection()
    cursor = conn.cursor()

    if search_query:
        param = f"%{search_query}%"
        cursor.execute("""
        SELECT id, patient_id, timestamp, age, gender, blood_pressure, overall_status,
               triage_badge, dr_grade, dr_stage_name, glaucoma_category, glaucoma_cdr,
               htn_grade, heart_risk_score, heart_risk_label, kidney_risk_score, kidney_risk_label
        FROM diagnostic_reports
        WHERE patient_id LIKE ? OR overall_status LIKE ? OR dr_stage_name LIKE ?
        ORDER BY id DESC
        """, (param, param, param))
    else:
        cursor.execute("""
        SELECT id, patient_id, timestamp, age, gender, blood_pressure, overall_status,
               triage_badge, dr_grade, dr_stage_name, glaucoma_category, glaucoma_cdr,
               htn_grade, heart_risk_score, heart_risk_label, kidney_risk_score, kidney_risk_label
        FROM diagnostic_reports
        ORDER BY id DESC
        """)

    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows


def get_report_by_id(report_id):
    """Retrieve full diagnostic JSON for a specific report."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT full_report_json FROM diagnostic_reports WHERE id = ?", (report_id,))
    row = cursor.fetchone()
    conn.close()
    if row:
        return json.loads(row["full_report_json"])
    return None


def delete_report(report_id):
    """Delete a report by ID."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM diagnostic_reports WHERE id = ?", (report_id,))
    deleted = cursor.rowcount > 0
    conn.commit()
    conn.close()
    return deleted


def get_clinical_stats():
    """Retrieve aggregate statistics for the registry view."""
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) AS total FROM diagnostic_reports")
    total = cursor.fetchone()["total"]

    cursor.execute("SELECT COUNT(*) AS high_priority FROM diagnostic_reports WHERE triage_badge IN ('CRITICAL', 'HIGH PRIORITY')")
    high_priority = cursor.fetchone()["high_priority"]

    cursor.execute("SELECT COUNT(*) AS dr_positive FROM diagnostic_reports WHERE dr_grade > 0")
    dr_positive = cursor.fetchone()["dr_positive"]

    cursor.execute("SELECT COUNT(*) AS glaucoma_suspects FROM diagnostic_reports WHERE glaucoma_vcdr >= 0.7")
    glaucoma_suspects = cursor.fetchone()["glaucoma_suspects"]

    conn.close()
    return {
        "total_screenings": total,
        "high_priority_cases": high_priority,
        "dr_positive_cases": dr_positive,
        "glaucoma_suspects": glaucoma_suspects
    }
