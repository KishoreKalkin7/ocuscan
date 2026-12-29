"""
Optic disc + cup model: a small U-Net run on a region of interest around the
optic disc (two-stage "locate, then segment" approach).

Shared by training (tools/train_disc_cup.py) and inference
(OpticDiscSegmentor) so both crop and normalise images identically.
"""
import json
import os
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch

from .vessel_unet import VesselUNet

DEFAULT_CONFIG = {
    "type": "disc_cup_roi_unet",
    "features": [16, 32, 64, 128],
    "attention": True,
    "input_size": 256,
    "roi_scale": 2.5,        # crop side = roi_scale x disc diameter
    "threshold": 0.5,
    # Vertical CDR cut-offs on THIS model's scale, chosen on training patients
    # (annotators differ in how tightly they draw the cup). None = assessor defaults.
    "vcdr_refer": None,
    "vcdr_borderline": None,
}


def load_sidecar(model_path: str, defaults: Dict) -> Dict:
    """Settings saved next to the weights (same name, .json)."""
    cfg = dict(defaults)
    side = os.path.splitext(model_path)[0] + ".json"
    if os.path.exists(side):
        with open(side) as f:
            cfg.update(json.load(f))
    return cfg


def build_disc_cup_model(cfg: Dict) -> VesselUNet:
    return VesselUNet(in_channels=3, out_channels=2, features=list(cfg["features"]),
                      use_attention=bool(cfg.get("attention", True)))


def crop_roi(image_bgr: np.ndarray, center: Tuple[float, float], side: float) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    """Square crop centred on `center`, zero-padded where it leaves the image. Returns crop and (x0, y0, side)."""
    side = int(max(16, round(side)))
    x0, y0 = int(round(center[0] - side / 2)), int(round(center[1] - side / 2))
    h, w = image_bgr.shape[:2]
    crop = np.zeros((side, side, image_bgr.shape[2]) if image_bgr.ndim == 3 else (side, side), image_bgr.dtype)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, x0 + side), min(h, y0 + side)
    if sx1 > sx0 and sy1 > sy0:
        crop[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = image_bgr[sy0:sy1, sx0:sx1]
    return crop, (x0, y0, side)


def roi_to_tensor(crop_bgr: np.ndarray, size: int) -> torch.Tensor:
    """RGB, resized, per-image standardised (robust to camera brightness differences)."""
    rgb = cv2.cvtColor(cv2.resize(crop_bgr, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    x = rgb.astype(np.float32) / 255.0
    valid = x.sum(axis=2) > 0.02
    if valid.any():
        mean = x[valid].mean(axis=0)
        std = x[valid].std(axis=0) + 1e-3
        x = (x - mean) / std
        x[~valid] = 0.0
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


def paste_back(mask_small: np.ndarray, box: Tuple[int, int, int], out_shape: Tuple[int, int]) -> np.ndarray:
    x0, y0, side = box
    big = cv2.resize(mask_small.astype(np.uint8), (side, side), interpolation=cv2.INTER_NEAREST)
    out = np.zeros(out_shape, np.uint8)
    h, w = out_shape
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, x0 + side), min(h, y0 + side)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0:sy1, sx0:sx1] = big[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0]
    return out


def largest_component(mask: np.ndarray) -> np.ndarray:
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if n <= 1:
        return np.zeros_like(mask, np.uint8)
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    m = (lab == k).astype(np.uint8)
    # fill holes
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, cnts, -1, 1, -1)
    return filled


def predict_disc_cup(model: torch.nn.Module, cfg: Dict, image_bgr: np.ndarray, center, disc_diameter: float,
                     device: torch.device) -> Optional[Dict[str, np.ndarray]]:
    crop, box = crop_roi(image_bgr, center, cfg["roi_scale"] * disc_diameter)
    x = roi_to_tensor(crop, int(cfg["input_size"])).unsqueeze(0).to(device)
    with torch.no_grad():
        p = model(x)[0].cpu().numpy()
    thr = float(cfg.get("threshold", 0.5))
    disc = largest_component(p[0] > thr)
    cup = largest_component((p[1] > thr) & (disc > 0)) & disc
    # confidence: mean disc probability inside the predicted disc, scaled by
    # how compact it is (a real disc is a solid oval)
    conf = float(p[0][disc > 0].mean()) if disc.any() else 0.0
    shape = image_bgr.shape[:2]
    return {"disc": paste_back(disc, box, shape), "cup": paste_back(cup, box, shape), "confidence": conf}
