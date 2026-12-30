"""
Retinal heart and kidney models trained with tools/train_systemic.py.

A model in model/systemic/ is used only if its own validation showed that
the photos add to the clinical inputs (permutation test p < 0.05 and a
positive bootstrap interval for the AUC gain). Until such a model exists,
nothing here is shown in the report.

Only models built from encoder features (not --measures) can run here,
because the app computes the encoder features for every scan anyway.
"""
from __future__ import annotations

import glob
import os
from typing import Any, Dict, List, Optional

import numpy as np

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model", "systemic")

# Which report section each trainable target belongs to.
TARGET_SECTION = {
    "acute_myocardial_infarction": "heart", "incident_cvd": "heart", "cvd": "heart", "mace": "heart",
    "vascular_disease": "heart", "cimt_thick": "heart",
    "nephropathy": "kidney", "ckd": "kidney", "incident_ckd": "kidney", "egfr_below_60": "kidney",
}

TARGET_LABEL = {
    "acute_myocardial_infarction": "previous heart attack",
    "vascular_disease": "vascular disease",
    "nephropathy": "diabetic kidney disease",
    "systemic_hypertension": "high blood pressure",
    "cimt_thick": "a thickened carotid artery wall (CIMT 0.9 mm or more)",
}


def form_to_inputs(age, gender, smoking, alcohol, bmi, hypertension) -> Dict[str, Optional[float]]:
    """Map the OcuScan form onto the training variables (unknown -> None, imputed by the model)."""
    sex = {"male": 1.0, "female": 0.0}.get(gender)
    return {
        "age": float(age) if age is not None else None,
        "sex": sex,
        "smoking": 1.0 if smoking == "current" else 0.0 if smoking in ("never", "former") else None,
        "obesity": None if bmi is None else float(bmi >= 30),
        "systemic_hypertension": None if hypertension is None else float(bool(hypertension)),
        "alcohol_consumption": None if not alcohol else float(alcohol in ("occasional", "frequent")),
    }


class RetinalRiskModels:
    def __init__(self, model_dir: str = MODEL_DIR):
        self.models: List[Dict[str, Any]] = []
        self.rejected: List[str] = []
        for path in sorted(glob.glob(os.path.join(model_dir, "model_*.joblib"))):
            import joblib
            bundle = joblib.load(path)
            v = bundle.get("validation", {})
            usable = (v.get("retina_adds_value") is True and "permutation_test" in v
                      and bundle.get("n_measures", 0) == 0 and bundle.get("n_embed", 0) > 0)
            (self.models if usable else self.rejected).append(bundle if usable else os.path.basename(path))

    def predict(self, embedding: np.ndarray, inputs: Dict[str, Optional[float]]) -> Dict[str, List[Dict]]:
        out: Dict[str, List[Dict]] = {"heart": [], "kidney": []}
        for b in self.models:
            section = TARGET_SECTION.get(b["target"])
            if section is None or embedding.shape[-1] != b["n_embed"]:
                continue
            clin = np.array([[np.nan if inputs.get(c) is None else inputs[c] for c in b["clinical_inputs"]]], float)
            x = np.concatenate([clin, embedding.reshape(1, -1)], axis=1)
            p = float(b["model"].predict_proba(x)[0, 1])
            v = b["validation"]
            out[section].append({
                "target": b["target"],
                "label": TARGET_LABEL.get(b["target"], b["target"].replace("_", " ")),
                "probability_percent": round(p * 100, 1),
                "dataset": b.get("dataset"),
                "auc": v["combined"]["auc"], "auc_95ci": v["combined"]["auc_95ci"],
                "clinical_only_auc": v["clinical"]["auc"], "auc_gain": v["auc_gain"],
                "permutation_p": v.get("permutation_test", {}).get("p_value"),
                "n": v["n"], "positives": v["positives"],
                "note": ("Trained and cross-validated on this dataset only. The probability is calibrated to "
                         "its population and has not been externally validated."),
            })
        return out
