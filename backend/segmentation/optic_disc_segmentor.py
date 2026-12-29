"""
Optic Disc & Cup Segmentation Inference Engine
================================================
Segments the optic disc and optic cup from retinal fundus images.
Computes the Cup-to-Disc Ratio (CDR) — the primary glaucoma biomarker.

Also performs:
- ISNT rule evaluation (Inferior > Superior > Nasal > Temporal rim thickness)
- Neuroretinal rim analysis
- Disc area measurement
- Peripapillary atrophy detection

Usage:
    segmentor = OpticDiscSegmentor(model_path="model/optic_disc_deeplab.pth")
    result = segmentor.segment(image_bytes)
"""

import os
import torch
import numpy as np
import cv2
import base64
import io
from PIL import Image
from scipy import ndimage

from .preprocessing import RetinalPreprocessor, expected_disc_fraction
from .models.optic_disc_model import OpticDiscDeepLab
from .models.disc_cup import DEFAULT_CONFIG as DISC_CUP_DEFAULTS, load_sidecar, build_disc_cup_model, predict_disc_cup


class OpticDiscSegmentor:
    """
    Optic disc and cup segmentation for glaucoma assessment.

    Clinically, this module provides:
    - CDR: Cup-to-Disc ratio (area-based and vertical)
    - ISNT rule compliance (healthy eyes follow I > S > N > T rim pattern)
    - Rim thickness in 4 quadrants
    - Disc hemorrhage risk flagging
    """

    # CDR clinical thresholds
    CDR_NORMAL = 0.3
    CDR_BORDERLINE = 0.5
    CDR_SUSPICIOUS = 0.6
    CDR_HIGH_RISK = 0.7

    def __init__(self, model_path: str = None, device: str = None):
        """
        Args:
            model_path: Path to trained DeepLabV3+ weights.
                       If None, uses classical image processing fallback.
            device: 'cuda' or 'cpu'. Auto-detects if None.
        """
        if device is None:
            self.device = torch.device(
                'cuda' if torch.cuda.is_available() else 'cpu'
            )
        else:
            self.device = torch.device(device)

        self.preprocessor = RetinalPreprocessor()
        self.model = None
        self.use_deep_learning = False
        self.model_type = "classical"
        self.cfg = None
        self.model_info = {"method": "classical", "weights": None}

        if model_path is not None and os.path.exists(model_path):
            try:
                cfg = load_sidecar(model_path, {**DISC_CUP_DEFAULTS, "type": "deeplab"})
                if cfg.get("type") == "disc_cup_roi_unet":
                    self.model = build_disc_cup_model(cfg).to(self.device)
                else:
                    self.model = OpticDiscDeepLab(num_classes=3, pretrained_backbone=False).to(self.device)
                self.model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
                self.model.eval()
                self.use_deep_learning = True
                self.model_type = cfg["type"]
                self.cfg = cfg
                self.model_info = {"method": self.model_type, "weights": os.path.basename(model_path),
                                   **{k: cfg[k] for k in ("trained_on", "test_metrics") if k in cfg}}
                print(f"[OK] Optic disc model loaded ({self.model_type}, {os.path.basename(model_path)})")
            except Exception as e:
                print(f"[WARN] Optic disc model could not be loaded ({e}); using classical method")
                self.model, self.use_deep_learning, self.model_type = None, False, "classical"
        else:
            print("[INFO] No trained optic disc model found; using classical method")

    def segment(self, image_bytes: bytes) -> dict:
        """
        Full optic disc/cup segmentation and analysis pipeline.

        Args:
            image_bytes: Raw image file bytes (JPG/PNG)

        Returns:
            dict with:
                - disc_mask: np.ndarray (H, W) — disc region binary mask
                - cup_mask: np.ndarray (H, W) — cup region binary mask
                - cdr: float — Cup-to-Disc Ratio (area-based)
                - vcdr: float — Vertical CDR (more clinically relevant)
                - disc_center: (x, y) — center of optic disc
                - disc_area_px: int — disc area in pixels
                - cup_area_px: int — cup area in pixels
                - rim_thickness: dict — ISNT quadrant rim widths
                - isnt_compliant: bool — follows healthy ISNT rule
                - glaucoma_risk_score: float — composite risk (0-100)
                - glaucoma_risk_label: str — "LOW"/"MODERATE"/"HIGH"
                - recommendation: str — clinical recommendation
                - overlay_b64: str — visualization overlay
        """
        # Preprocess
        prep = self.preprocessor.preprocess_for_optic_disc(image_bytes)
        fov = prep['fov_mask']
        h_orig, w_orig = prep['original_size']

        # Unenhanced copy on the same padded canvas: CLAHE flattens the
        # disc's brightness, which is exactly the cue used to find it.
        canvas_bgr = self.preprocessor.standardize_size(
            prep['original_bgr'], prep['processed'].shape[0])

        fovea_center = None
        failure_reason = None
        if self.model_type == "disc_cup_roi_unet":
            cls = self._predict_roi_unet(canvas_bgr, fov)
            disc_mask, cup_mask = cls["disc_mask"], cls["cup_mask"]
            disc_found = cls["disc_found"]
            cdr_measurable = cls["cdr_measurable"]
            failure_reason = cls["reason"]
            disc_center = cls["disc_center"]
            expected_dd = cls["expected_diameter"]
        elif self.use_deep_learning:
            disc_mask, cup_mask = self._predict_deeplab(prep['processed'])
            disc_found = disc_mask.sum() > 0
            cdr_measurable = disc_found and cup_mask.sum() > 0
            disc_mask = disc_mask * fov
            cup_mask = (cup_mask * fov) & disc_mask
            disc_center = self._find_centroid(disc_mask)
            expected_dd = self.preprocessor.fov_geometry(fov)["diameter"] * expected_disc_fraction()
        else:
            cls = self._predict_classical(canvas_bgr, fov)
            disc_mask, cup_mask = cls["disc_mask"], cls["cup_mask"]
            disc_found = cls["disc_found"]
            cdr_measurable = cls["cdr_measurable"]
            failure_reason = cls["reason"]
            disc_center = cls["disc_center"]
            expected_dd = cls["expected_diameter"]

        if disc_found:
            fov_info = self.preprocessor.locate_fovea(
                canvas_bgr, fov, disc_center, expected_dd)
            fovea_center = fov_info["center"]

        # Compute areas
        disc_area = int(disc_mask.sum())
        cup_area = int(cup_mask.sum())

        if cdr_measurable:
            cdr = cup_area / disc_area if disc_area > 0 else 0.0
            vcdr = self._compute_vertical_cdr(disc_mask, cup_mask)
            rim_thickness = self._compute_rim_thickness(
                disc_mask, cup_mask, disc_center, fovea_center
            )
            isnt_compliant = self._check_isnt_rule(rim_thickness)
            risk_score, risk_label = self._compute_glaucoma_risk(
                cdr, vcdr, isnt_compliant, rim_thickness
            )
            recommendation = self._get_recommendation(risk_label)
        else:
            # Never report a ratio we could not measure.
            cdr = vcdr = None
            rim_thickness = None
            isnt_compliant = None
            risk_score, risk_label = None, "INDETERMINATE"
            recommendation = (
                "Optic disc could not be measured reliably on this image. "
                "Review image quality or assess the optic nerve clinically."
            )

        # Visualization (masks mapped back onto the original photo)
        overlay_b64 = self._create_overlay(
            prep['original_bgr'], disc_mask, cup_mask, prep['scale_info']
        )

        disc_mask_b64 = self._encode_mask(disc_mask, color=(0, 255, 0))
        cup_mask_b64 = self._encode_mask(cup_mask, color=(255, 0, 0))

        # Masks and points in original-image coordinates, so callers can
        # combine them with the photo without re-deriving the padding.
        si = prep['scale_info']
        def to_orig(pt):
            if pt is None:
                return None
            return (int((pt[0] - si['x_offset']) / si['scale']),
                    int((pt[1] - si['y_offset']) / si['scale']))

        return {
            'disc_mask': disc_mask,
            'cup_mask': cup_mask,
            'disc_mask_full': self.preprocessor.unletterbox(
                disc_mask, si, (h_orig, w_orig)),
            'disc_found': bool(disc_found),
            'cdr_measurable': bool(cdr_measurable),
            'failure_reason': failure_reason,
            'cdr': None if cdr is None else round(float(cdr), 3),
            'vcdr': None if vcdr is None else round(float(vcdr), 3),
            'disc_center': disc_center,
            'disc_center_full': to_orig(disc_center) if disc_found else None,
            'fovea_center_full': to_orig(fovea_center),
            'disc_diameter_full': float(expected_dd / si['scale']),
            'disc_area_px': disc_area,
            'cup_area_px': cup_area,
            'rim_thickness': rim_thickness,
            'isnt_compliant': isnt_compliant,
            'glaucoma_risk_score': None if risk_score is None else round(risk_score, 1),
            'glaucoma_risk_label': risk_label,
            'recommendation': recommendation,
            'overlay_b64': overlay_b64,
            'disc_mask_b64': disc_mask_b64,
            'cup_mask_b64': cup_mask_b64,
            'scale_info': si,
            'method': self.model_type,
            'vcdr_thresholds': ({"refer": self.cfg.get("vcdr_refer"), "borderline": self.cfg.get("vcdr_borderline")}
                                if self.cfg and self.cfg.get("vcdr_refer") else None),
        }

    def _predict_deeplab(self, processed: np.ndarray) -> tuple:
        """Run DeepLabV3+ inference."""
        # processed is (H, W, 3) float32 [0, 1]
        # Convert to (1, 3, H, W) tensor
        tensor = torch.from_numpy(processed).permute(2, 0, 1).unsqueeze(0)
        tensor = tensor.to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            pred = torch.argmax(logits, dim=1).squeeze().cpu().numpy()

        disc_mask = (pred >= 1).astype(np.uint8)  # Disc includes cup
        cup_mask = (pred == 2).astype(np.uint8)

        return disc_mask, cup_mask

    # Plausibility limits, as multiples of the expected disc diameter
    # (FOV diameter / 7). Outside these the segmentation is rejected
    # instead of producing a meaningless cup-to-disc ratio.
    DISC_DIAMETER_RANGE = (0.55, 1.7)
    MIN_DISC_AXIS_RATIO = 0.6
    # A real disc is >= ~1.15x brighter than the median retina at disc scale
    # (PAPILA: 5th percentile 1.21); blank or unevenly lit retinas score 1.00-1.10.
    # (The old gate, 2.5 robust SDs, rejected ~40% of real discs on PAPILA.)
    MIN_DISC_BRIGHTNESS_RATIO = 1.15

    def _predict_roi_unet(self, canvas_bgr: np.ndarray, fov_mask: np.ndarray) -> dict:
        """Trained model: locate the disc classically, then segment disc and cup in a crop around it."""
        h, w = canvas_bgr.shape[:2]
        empty = np.zeros((h, w), dtype=np.uint8)
        out = {"disc_mask": empty, "cup_mask": empty.copy(), "disc_found": False, "cdr_measurable": False,
               "reason": None, "disc_center": None, "expected_diameter": None}
        loc = self.preprocessor.locate_optic_disc(canvas_bgr, fov_mask)
        dd = loc["expected_diameter"]
        out["expected_diameter"] = dd
        lo, hi = self.DISC_DIAMETER_RANGE
        best = None
        # Check each bright candidate with the model; keep the most confident
        # plausible disc (the brightest spot is a reflex or lesion in ~1 in 8 photos).
        for cand in loc.get("candidates") or [loc]:
            if cand["brightness_ratio"] < self.MIN_DISC_BRIGHTNESS_RATIO:
                continue
            pred = predict_disc_cup(self.model, self.cfg, canvas_bgr, cand["center"], dd, self.device)
            disc = pred["disc"] & fov_mask.astype(np.uint8)
            if disc.sum() == 0:
                continue
            eq = 2.0 * np.sqrt(disc.sum() / np.pi)
            if not (lo * dd <= eq <= hi * dd):
                continue
            if best is None or pred["confidence"] > best[0]["confidence"]:
                best = (pred, disc)
        if best is None:
            out["reason"] = ("No optic disc visible (no bright disc-sized region)."
                             if loc["brightness_ratio"] < self.MIN_DISC_BRIGHTNESS_RATIO
                             else "Model found no plausible optic disc.")
            return out
        pred, disc = best
        ys, xs = np.nonzero(disc)
        out.update(disc_mask=disc, disc_found=True, disc_center=self._find_centroid(disc),
                   expected_diameter=float(ys.max() - ys.min() + 1))
        cup = pred["cup"] & disc
        ratio = cup.sum() / max(disc.sum(), 1)
        if not (0.02 <= ratio <= 0.9):
            out["reason"] = "Optic cup size implausible."
            return out
        out.update(cup_mask=cup, cdr_measurable=True)
        return out

    def _predict_classical(self, canvas_bgr: np.ndarray,
                           fov_mask: np.ndarray) -> dict:
        """
        Classical optic disc/cup detection (fallback when no trained model).

        1. Locate the disc centre as the brightest blob at disc scale.
        2. Work only inside a region ~2.5 disc diameters wide around it.
        3. Remove vessels with a morphological closing (they cross the disc
           and break thresholding).
        4. Disc = Otsu threshold of brightness inside that region, the blob
           at the centre, fitted with an ellipse.
        5. Cup = brightest (palest) part of the disc, Otsu inside the disc.
        6. Reject results whose size or shape is not anatomically plausible.

        The old version thresholded the whole image and kept the largest
        bright region, which was usually the entire retina.
        """
        h, w = canvas_bgr.shape[:2]
        empty = np.zeros((h, w), dtype=np.uint8)
        result = {"disc_mask": empty, "cup_mask": empty.copy(),
                  "disc_found": False, "cdr_measurable": False,
                  "reason": None, "disc_center": None,
                  "expected_diameter": None}

        loc = self.preprocessor.locate_optic_disc(canvas_bgr, fov_mask)
        dd = loc["expected_diameter"]
        result["expected_diameter"] = dd
        if loc["brightness_ratio"] < self.MIN_DISC_BRIGHTNESS_RATIO:
            result["reason"] = "No optic disc visible (no bright disc-sized region)."
            return result

        cx, cy = loc["center"]
        r_roi = int(1.3 * dd)
        x0, x1 = max(0, cx - r_roi), min(w, cx + r_roi + 1)
        y0, y1 = max(0, cy - r_roi), min(h, cy + r_roi + 1)
        roi = canvas_bgr[y0:y1, x0:x1]
        roi_fov = fov_mask[y0:y1, x0:x1]

        # Vessel removal: vessels are dark lines narrower than ~dd/5.
        k = max(3, int(dd / 5) | 1)
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        red = cv2.morphologyEx(roi[:, :, 2], cv2.MORPH_CLOSE, se)
        green = cv2.morphologyEx(roi[:, :, 1], cv2.MORPH_CLOSE, se)
        lum = cv2.addWeighted(red, 0.5, green, 0.5, 0)
        lum = cv2.GaussianBlur(lum, (0, 0), max(dd / 20.0, 1.0))

        # Only consider pixels within 1.1 dd of the located centre.
        yy, xx = np.mgrid[y0:y1, x0:x1]
        near = ((xx - cx) ** 2 + (yy - cy) ** 2 <= (1.1 * dd) ** 2) & (roi_fov > 0)
        vals = lum[near]
        if vals.size < 50:
            result["reason"] = "Optic disc region lies outside the retina."
            return result
        thr, _ = cv2.threshold(vals.reshape(-1, 1).astype(np.uint8), 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        cand = ((lum > thr) & near).astype(np.uint8)
        cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, se)

        n, labels, stats, cents = cv2.connectedComponentsWithStats(cand)
        if n <= 1:
            result["reason"] = "Optic disc boundary not found."
            return result
        lcx, lcy = cx - x0, cy - y0
        label = labels[lcy, lcx]
        if label == 0:  # centre not inside a blob: take the nearest blob
            d = [(cents[i][0] - lcx) ** 2 + (cents[i][1] - lcy) ** 2
                 for i in range(1, n)]
            label = 1 + int(np.argmin(d))
        blob = (labels == label).astype(np.uint8)
        contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
        contour = max(contours, key=cv2.contourArea)
        if len(contour) < 5:
            result["reason"] = "Optic disc boundary too small to fit."
            return result
        (ex, ey), (ma, mb), ang = cv2.fitEllipse(contour)
        eq_diam = float(np.sqrt(ma * mb))
        axis_ratio = min(ma, mb) / max(ma, mb) if max(ma, mb) > 0 else 0
        lo, hi = self.DISC_DIAMETER_RANGE
        if not (lo * dd <= eq_diam <= hi * dd):
            result["reason"] = (f"Detected disc size implausible "
                                f"({eq_diam / dd:.2f} x expected).")
            return result
        if axis_ratio < self.MIN_DISC_AXIS_RATIO:
            result["reason"] = "Detected disc shape implausible (too elongated)."
            return result

        disc_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(disc_mask, ((ex + x0, ey + y0), (ma, mb), ang), 1, -1)
        disc_mask &= fov_mask.astype(np.uint8)
        result["disc_mask"] = disc_mask
        result["disc_found"] = True
        result["disc_center"] = self._find_centroid(disc_mask)

        # Cup: palest part of the disc. Use green (best pallor contrast)
        # after a lighter vessel closing.
        k2 = max(3, int(dd / 8) | 1)
        se2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k2, k2))
        g_full = cv2.morphologyEx(canvas_bgr[:, :, 1], cv2.MORPH_CLOSE, se2)
        g_full = cv2.GaussianBlur(g_full, (0, 0), max(dd / 25.0, 1.0))
        disc_vals = g_full[disc_mask > 0]
        if disc_vals.size < 30 or disc_vals.max() - disc_vals.min() < 8:
            result["reason"] = "Optic cup not distinguishable (low contrast)."
            return result
        cthr, _ = cv2.threshold(disc_vals.reshape(-1, 1), 0, 255,
                                cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        cup_bin = ((g_full > cthr) & (disc_mask > 0)).astype(np.uint8)
        cup_bin = cv2.morphologyEx(cup_bin, cv2.MORPH_OPEN, se2)
        cc, _ = cv2.findContours(cup_bin, cv2.RETR_EXTERNAL,
                                 cv2.CHAIN_APPROX_NONE)
        if not cc:
            result["reason"] = "Optic cup not found."
            return result
        cup_c = max(cc, key=cv2.contourArea)
        cup_mask = np.zeros((h, w), dtype=np.uint8)
        if len(cup_c) >= 5:
            cv2.ellipse(cup_mask, cv2.fitEllipse(cup_c), 1, -1)
        else:
            cv2.drawContours(cup_mask, [cup_c], -1, 1, -1)
        cup_mask &= disc_mask
        ratio = cup_mask.sum() / max(disc_mask.sum(), 1)
        if not (0.02 <= ratio <= 0.9):
            result["reason"] = "Optic cup size implausible."
            return result
        result["cup_mask"] = cup_mask
        result["cdr_measurable"] = True
        return result

    def _compute_vertical_cdr(self, disc_mask: np.ndarray,
                               cup_mask: np.ndarray) -> float:
        """
        Compute Vertical Cup-to-Disc Ratio (VCDR).
        VCDR is more clinically relevant than area-based CDR because
        glaucomatous damage typically progresses vertically.
        """
        # Find vertical extent of disc and cup
        disc_rows = np.where(disc_mask.any(axis=1))[0]
        cup_rows = np.where(cup_mask.any(axis=1))[0]

        if len(disc_rows) == 0:
            return 0.0

        disc_height = disc_rows[-1] - disc_rows[0] + 1
        cup_height = (
            cup_rows[-1] - cup_rows[0] + 1
        ) if len(cup_rows) > 0 else 0

        return cup_height / disc_height if disc_height > 0 else 0.0

    def _find_centroid(self, mask: np.ndarray) -> tuple:
        """Find the centroid of a binary mask."""
        moments = cv2.moments(mask.astype(np.uint8))
        if moments['m00'] == 0:
            h, w = mask.shape
            return (w // 2, h // 2)
        cx = int(moments['m10'] / moments['m00'])
        cy = int(moments['m01'] / moments['m00'])
        return (cx, cy)

    def _compute_rim_thickness(self, disc_mask: np.ndarray,
                                cup_mask: np.ndarray,
                                center: tuple,
                                fovea_center: tuple = None) -> dict:
        """
        Neuroretinal rim (disc minus cup) in 4 quadrants, as % of each
        disc quadrant. ISNT rule: Inferior >= Superior >= Nasal >= Temporal.

        Temporal is the side facing the fovea. It is taken from the
        detected fovea position (or, failing that, the side of the image
        the disc is NOT on), so it is correct for both eyes. The old code
        always treated image-right as temporal, which is wrong for right eyes.
        """
        cx, cy = center
        h, w = disc_mask.shape

        if fovea_center is not None:
            temporal_is_right = fovea_center[0] > cx
        else:
            temporal_is_right = cx < w / 2

        y_grid, x_grid = np.mgrid[0:h, 0:w]
        angles = np.arctan2(y_grid - cy, x_grid - cx)

        superior_mask = (angles < -np.pi / 4) & (angles > -3 * np.pi / 4)
        inferior_mask = (angles > np.pi / 4) & (angles < 3 * np.pi / 4)
        right_mask = (np.abs(angles) < np.pi / 4)
        left_mask = (np.abs(angles) > 3 * np.pi / 4)
        temporal_mask = right_mask if temporal_is_right else left_mask
        nasal_mask = left_mask if temporal_is_right else right_mask

        rim = disc_mask.astype(int) - cup_mask.astype(int)
        rim = np.clip(rim, 0, 1)

        def quadrant_thickness(quad_mask):
            rim_in_quad = rim * quad_mask
            disc_in_quad = disc_mask * quad_mask
            if disc_in_quad.sum() == 0:
                return 0.0
            return float(rim_in_quad.sum() / max(disc_in_quad.sum(), 1)) * 100

        return {
            'superior': round(quadrant_thickness(superior_mask), 1),
            'inferior': round(quadrant_thickness(inferior_mask), 1),
            'nasal': round(quadrant_thickness(nasal_mask), 1),
            'temporal': round(quadrant_thickness(temporal_mask), 1),
        }
    def _check_isnt_rule(self, rim: dict) -> bool:
        """
        Check if the neuroretinal rim follows the ISNT rule.
        In healthy eyes: Inferior ≥ Superior ≥ Nasal ≥ Temporal

        Violation of this rule suggests glaucomatous damage.
        """
        return (
            rim['inferior'] >= rim['superior'] >= rim['nasal']
            >= rim['temporal']
        )

    def _compute_glaucoma_risk(self, cdr: float, vcdr: float,
                                isnt_compliant: bool,
                                rim: dict) -> tuple:
        """
        Compute composite glaucoma risk score (0-100).

        Scoring factors:
        - CDR value (weighted 40%)
        - VCDR value (weighted 30%)
        - ISNT rule violation (weighted 20%)
        - Rim asymmetry (weighted 10%)
        """
        # CDR component (0-40)
        if cdr < self.CDR_NORMAL:
            cdr_score = 0
        elif cdr < self.CDR_BORDERLINE:
            cdr_score = (cdr - self.CDR_NORMAL) / (
                self.CDR_BORDERLINE - self.CDR_NORMAL
            ) * 15
        elif cdr < self.CDR_SUSPICIOUS:
            cdr_score = 15 + (cdr - self.CDR_BORDERLINE) / (
                self.CDR_SUSPICIOUS - self.CDR_BORDERLINE
            ) * 10
        elif cdr < self.CDR_HIGH_RISK:
            cdr_score = 25 + (cdr - self.CDR_SUSPICIOUS) / (
                self.CDR_HIGH_RISK - self.CDR_SUSPICIOUS
            ) * 10
        else:
            cdr_score = 35 + min((cdr - self.CDR_HIGH_RISK) * 50, 5)
        cdr_score = min(cdr_score, 40)

        # VCDR component (0-30)
        vcdr_score = min(vcdr * 42.8, 30)  # 0.7 → 30

        # ISNT component (0-20)
        isnt_score = 0 if isnt_compliant else 20

        # Rim asymmetry component (0-10)
        rim_values = list(rim.values())
        if max(rim_values) > 0:
            rim_range = max(rim_values) - min(rim_values)
            rim_asymmetry = rim_range / max(rim_values)
            rim_score = rim_asymmetry * 10
        else:
            rim_score = 10

        total = cdr_score + vcdr_score + isnt_score + rim_score
        total = min(max(total, 0), 100)

        if total < 25:
            label = "LOW"
        elif total < 55:
            label = "MODERATE"
        else:
            label = "HIGH"

        return total, label

    def _get_recommendation(self, risk_label: str) -> str:
        """Get clinical recommendation based on risk level."""
        recommendations = {
            "LOW": (
                "No significant signs of glaucomatous damage detected. "
                "Recommend routine eye examination every 1-2 years."
            ),
            "MODERATE": (
                "Some features suggestive of possible glaucomatous changes. "
                "Recommend comprehensive eye exam including IOP measurement, "
                "visual field test, and OCT RNFL analysis within 3 months."
            ),
            "HIGH": (
                "Features strongly suggestive of glaucomatous damage. "
                "Urgent referral to ophthalmologist recommended. "
                "IOP measurement, gonioscopy, visual field test, and "
                "OCT RNFL analysis are needed promptly."
            ),
        }
        return recommendations.get(risk_label, recommendations["LOW"])

    def _create_overlay(self, original_bgr: np.ndarray,
                        disc_mask: np.ndarray, cup_mask: np.ndarray,
                        scale_info: dict) -> str:
        """
        Create overlay visualization:
        - Optic disc boundary in green
        - Optic cup boundary in red
        - Rim area in semi-transparent yellow
        Masks are un-padded before resizing so they line up with the photo.
        """
        h, w = original_bgr.shape[:2]

        disc_resized = self.preprocessor.unletterbox(disc_mask, scale_info, (h, w))
        cup_resized = self.preprocessor.unletterbox(cup_mask, scale_info, (h, w))

        overlay = original_bgr.copy()

        # Rim area (disc minus cup) in yellow
        rim = disc_resized & ~cup_resized
        overlay[rim > 0] = (
            overlay[rim > 0] * 0.6 +
            np.array([0, 255, 255]) * 0.4
        ).astype(np.uint8)

        # Cup area in red
        overlay[cup_resized > 0] = (
            overlay[cup_resized > 0] * 0.6 +
            np.array([0, 0, 255]) * 0.4
        ).astype(np.uint8)

        # Draw disc contour in green
        disc_contours, _ = cv2.findContours(
            disc_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(overlay, disc_contours, -1, (0, 255, 0), 2)

        # Draw cup contour in red
        cup_contours, _ = cv2.findContours(
            cup_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(overlay, cup_contours, -1, (0, 0, 255), 2)

        # Encode
        rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        buffer = io.BytesIO()
        pil_img.save(buffer, format='PNG')
        return base64.b64encode(buffer.getvalue()).decode('utf-8')

    def _encode_mask(self, mask: np.ndarray,
                     color: tuple = (255, 255, 255)) -> str:
        """Encode a colored mask as base64 PNG."""
        h, w = mask.shape
        colored = np.zeros((h, w, 3), dtype=np.uint8)
        colored[mask > 0] = color
        pil_img = Image.fromarray(colored)
        buffer = io.BytesIO()
        pil_img.save(buffer, format='PNG')
        return base64.b64encode(buffer.getvalue()).decode('utf-8')
