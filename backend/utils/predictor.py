"""
OcuScan systemic-risk predictor.

Two separate things come out of this module, and they are kept apart on
purpose:

1. **AI model output**: the raw sigmoid output of the trained dual-eye
   EfficientNet network, for heart and kidney. The network's only patient
   inputs are age and sex (that is how it was trained: `metadata_mlp` has 2
   inputs). The output is uncalibrated and its reported AUCs have no
   evaluation script or dataset behind them in this repo, so it is shown as a
   research output and never drives triage.

2. **Validated clinical scores** (diagnosis/systemic_risk.py): the WHO 2019
   10-year cardiovascular risk model and the SCORED kidney questionnaire.
   These are what the report shows as the heart and kidney results. They
   replaced a hand-made risk-factor points index that had no published basis.

The old code blended (1) into (2) as `raw * 2500` capped at 15 points, so
the network added the same 15 points to every patient while the score was
presented as an AI prediction with "AUC 0.907".
"""
import base64
import io
import json
import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

from diagnosis.systemic_risk import heart_risk as who_heart_risk, kidney_risk as scored_kidney_risk
from utils.retinal_risk import RetinalRiskModels, form_to_inputs


# ── Model Definition (must match the trained checkpoint) ─────────────
class OcuScanModel(nn.Module):
    """Shared encoder for both eyes + 2-input metadata MLP (age, sex) + two heads."""

    def __init__(self, model_name: str = "efficientnet_b4"):
        super().__init__()
        self.encoder = timm.create_model(model_name, pretrained=False, num_classes=0)
        enc_out = self.encoder.num_features

        self.metadata_mlp = nn.Sequential(
            nn.Linear(2, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 64), nn.ReLU()
        )
        self.fusion = nn.Sequential(
            nn.Linear(enc_out * 2 + 64, 512), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.3)
        )
        self.heart_head = nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 1), nn.Sigmoid())
        self.kidney_head = nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 1), nn.Sigmoid())

    def heads_from_features(self, left_feat, right_feat, metadata):
        fused = self.fusion(torch.cat([left_feat, right_feat, self.metadata_mlp(metadata)], dim=1))
        return self.heart_head(fused), self.kidney_head(fused)

    def forward(self, left, right, metadata):
        return self.heads_from_features(self.encoder(left), self.encoder(right), metadata)


# ── GradCAM wrapper: one eye varies, everything else is the REAL input ─
class SingleEyeCAMWrapper(nn.Module):
    """
    Runs the encoder only on the eye being explained. The other eye's
    features and the patient's real age/sex are fixed inputs, so the heatmap
    explains the prediction the patient actually got. (The old wrapper fed a
    copy of the left eye as the right eye and fixed metadata at [0.5, 0.5].)
    Running the shared encoder once per forward also keeps GradCAM's hooks
    on a single pass.
    """

    def __init__(self, model: OcuScanModel, other_feat: torch.Tensor,
                 metadata: torch.Tensor, eye: str, task: str):
        super().__init__()
        self.model, self.other_feat, self.metadata = model, other_feat, metadata
        self.eye, self.task = eye, task

    def forward(self, x):
        feat = self.model.encoder(x)
        n = self.metadata.shape[0]  # one row per sex value when sex is "other"
        feat_n, other_n = feat.expand(n, -1), self.other_feat.expand(n, -1)
        left, right = (feat_n, other_n) if self.eye == "left" else (other_n, feat_n)
        heart, kidney = self.model.heads_from_features(left, right, self.metadata)
        out = heart if self.task == "heart" else kidney
        return out.mean(dim=0, keepdim=True)


class _ScalarTarget:
    def __call__(self, model_output):
        return model_output.squeeze()


# ── Risk-factor burden (rule-based, transparent) ─────────────────────
def parse_blood_pressure(bp: Optional[str]) -> Tuple[Optional[int], Optional[int]]:
    if not bp or "/" not in str(bp):
        return None, None
    try:
        s, d = str(bp).split("/")[:2]
        s, d = int(s.strip()), int(d.strip())
        if 60 <= s <= 300 and 30 <= d <= 200:
            return s, d
    except ValueError:
        pass
    return None, None


def compute_bmi(height_cm: Optional[float], weight_kg: Optional[float]) -> Optional[float]:
    if height_cm and weight_kg and height_cm > 50 and weight_kg > 10:
        return round(weight_kg / (height_cm / 100.0) ** 2, 1)
    return None


def measured_hypertension(sbp: Optional[int], dbp: Optional[int]) -> Optional[bool]:
    """Office blood pressure of 140/90 or more."""
    if sbp is None:
        return None
    return sbp >= 140 or (dbp is not None and dbp >= 90)


def combined_hypertension(diagnosed: Optional[bool], sbp: Optional[int], dbp: Optional[int]) -> Optional[bool]:
    """High blood pressure if diagnosed/treated or measured 140/90+; unknown if neither is known."""
    measured = measured_hypertension(sbp, dbp)
    if diagnosed or measured:
        return True
    if diagnosed is False or measured is False:
        return False
    return None


def clinical_scores(age, gender, blood_pressure, diabetes, smoking, height, weight, cholesterol=None,
                    hypertension_diagnosed=None, cvd_history=None, heart_failure=None,
                    leg_circulation=None, anaemia=None, proteinuria=None) -> Dict[str, dict]:
    """WHO 10-year cardiovascular risk and SCORED kidney screen from the patient form."""
    sbp, dbp = parse_blood_pressure(blood_pressure)
    bmi = compute_bmi(height, weight)
    hypertension = combined_hypertension(hypertension_diagnosed, sbp, dbp)
    heart = who_heart_risk(age, gender, sbp, smoking, bmi, cholesterol, diabetes, cvd_history)
    heart["score_type"] = "who_cvd_10yr_percent"
    kidney = scored_kidney_risk(age, gender, hypertension, diabetes, anaemia, cvd_history, heart_failure,
                                leg_circulation, proteinuria)
    kidney["score_type"] = "scored_points"
    return {"heart": heart, "kidney": kidney}


class OcuScanPredictor:
    def __init__(self, model_path: str, config_path: str = None):
        config_path = config_path or os.path.join(os.path.dirname(model_path), "model_config.json")
        with open(config_path) as f:
            self.config = json.load(f)
        # Use the training resolution recorded with the weights. The old code
        # hard-coded 380 px while the model was trained at 256 px; at 380 the
        # heart output even ranks the healthy sample above the DR sample.
        self.img_size = int(self.config["img_size"])
        self.retinal_models = RetinalRiskModels()
        self.model_name = self.config.get("model_name", "efficientnet_b4")

        self.device = torch.device("cpu")
        self.model = OcuScanModel(self.model_name).to(self.device)
        state = torch.load(model_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()
        print(f"OcuScan model loaded ({self.model_name}, {self.img_size}px)")

        self.transform = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    # -- preprocessing -------------------------------------------------
    @staticmethod
    def apply_clahe(img: Image.Image) -> Image.Image:
        arr = np.array(img)
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
        return Image.fromarray(cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB))

    def preprocess(self, image_bytes: bytes) -> Tuple[torch.Tensor, np.ndarray]:
        """Returns the model tensor and the same image as RGB float [0,1] for heatmap overlays."""
        img = self.apply_clahe(Image.open(io.BytesIO(image_bytes)).convert("RGB"))
        display = np.asarray(img.resize((self.img_size, self.img_size), Image.BILINEAR),
                             dtype=np.float32) / 255.0
        return self.transform(img), display

    @staticmethod
    def encode_metadata(age: int, gender: str) -> Tuple[torch.Tensor, str]:
        """
        Encoding used by the network: [age / 100, 1 if male else 0].
        Sex other than male/female has no training value, so both are run and
        averaged instead of silently treating the patient as female.
        """
        a = float(age) / 100.0
        g = (gender or "").lower()
        if g == "male":
            return torch.tensor([[a, 1.0]]), "male"
        if g == "female":
            return torch.tensor([[a, 0.0]]), "female"
        return torch.tensor([[a, 1.0], [a, 0.0]]), "averaged over male/female"

    # -- explanations ----------------------------------------------------
    def generate_gradcam(self, eye_tensor: torch.Tensor, other_feat: torch.Tensor,
                         metadata: torch.Tensor, display: np.ndarray, eye: str, task: str) -> str:
        wrapped = SingleEyeCAMWrapper(self.model, other_feat, metadata, eye, task).eval()
        # Context manager releases GradCAM's hooks (they used to pile up on
        # the encoder with every request).
        with GradCAM(model=wrapped, target_layers=[self.model.encoder.conv_head]) as cam:
            grayscale = cam(input_tensor=eye_tensor.unsqueeze(0), targets=[_ScalarTarget()])[0]
        overlay = show_cam_on_image(display, grayscale, use_rgb=True)
        buf = io.BytesIO()
        Image.fromarray(overlay).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    # -- main entry ------------------------------------------------------
    def predict(self, left_bytes: bytes, right_bytes: bytes, age: int, gender: str,
                blood_pressure: str = None, diabetes: bool = False, smoking: str = "never",
                family_history: bool = False, height: float = None, weight: float = None,
                dr_grade: int = None, explain: bool = True, cholesterol: float = None,
                hypertension_diagnosed: Optional[bool] = None, cvd_history: Optional[bool] = None,
                heart_failure: Optional[bool] = None, leg_circulation: Optional[bool] = None,
                anaemia: Optional[bool] = None, proteinuria: Optional[bool] = None,
                alcohol: Optional[str] = None) -> dict:
        left_t, left_disp = self.preprocess(left_bytes)
        right_t, right_disp = self.preprocess(right_bytes)
        meta, sex_used = self.encode_metadata(age, gender)

        with torch.no_grad():
            left_feat = self.model.encoder(left_t.unsqueeze(0))
            right_feat = self.model.encoder(right_t.unsqueeze(0))
            n = meta.shape[0]
            heart, kidney = self.model.heads_from_features(
                left_feat.expand(n, -1), right_feat.expand(n, -1), meta)
        heart_p, kidney_p = float(heart.mean()), float(kidney.mean())

        scores = clinical_scores(age, gender, blood_pressure, diabetes, smoking, height, weight,
                                 cholesterol, hypertension_diagnosed, cvd_history, heart_failure,
                                 leg_circulation, anaemia, proteinuria)

        model_note = (
            "Raw output of the dual-eye neural network. It is uncalibrated (not a probability "
            "of disease), its reported AUC has not been reproduced, and it does not affect triage."
        )
        inputs_used = ["left fundus photo", "right fundus photo", "age", f"sex ({sex_used})"]

        # Retinal models trained on real outcomes (only those that passed their
        # added-value test are loaded; none ship with the app yet).
        sbp, dbp = parse_blood_pressure(blood_pressure)
        inputs = form_to_inputs(age, gender, smoking, alcohol, compute_bmi(height, weight),
                                combined_hypertension(hypertension_diagnosed, sbp, dbp))
        embedding = ((left_feat + right_feat) / 2).cpu().numpy()
        retinal = self.retinal_models.predict(embedding, inputs) if self.retinal_models.models else {}

        result = {}
        for task, prob, other in (("heart", heart_p, "kidney"), ("kidney", kidney_p, "heart")):
            entry = dict(scores[task])
            entry["retinal_models"] = retinal.get(task, [])
            entry["model_output"] = {
                "value": round(prob, 4),
                "percent": round(prob * 100, 2),
                "calibrated": False,
                "inputs_used": inputs_used,
                "note": model_note,
            }
            if explain:
                entry["gradcam"] = self.generate_gradcam(left_t, right_feat, meta, left_disp, "left", task)
                entry["gradcam_right"] = self.generate_gradcam(right_t, left_feat, meta, right_disp, "right", task)
            result[f"{task}_risk"] = entry

        result["model_info"] = {
            "architecture": f"{self.model_name}, shared encoder for both eyes, 2-input metadata MLP",
            "input_size_px": self.img_size,
            "patient_inputs": ["age / 100", "sex (male = 1)"],
            "reported_metrics": {k: v for k, v in self.config.items() if k.endswith("_auc")},
            "metrics_verified": bool(self.config.get("metrics_verified", False)),
            "metrics_note": self.config.get("metrics_note"),
            "validated_retinal_models": [b["target"] for b in self.retinal_models.models],
        }
        return result
