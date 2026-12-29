"""
Vessel Segmentation Inference Engine
======================================
High-level wrapper for retinal vessel segmentation.
Handles preprocessing, model inference, post-processing, skeletonization,
and morphometric feature extraction from the vessel map.

Supports two modes:
1. Deep Learning (U-Net) — when a trained model is available
2. Classical (Frangi filter) — fallback when no model is trained

Usage:
    segmentor = VesselSegmentor(model_path="model/vessel_unet.pth")
    result = segmentor.segment(image_bytes)
    # result contains: binary_mask, skeleton, vessel_density, overlay, stats
"""

import os
import torch
import numpy as np
import cv2
import base64
import io
from PIL import Image
from scipy import ndimage
from skimage.morphology import skeletonize, remove_small_objects
from skimage.filters import frangi, sato

from .preprocessing import RetinalPreprocessor
from .models.vessel_unet import VesselUNet
from .models.disc_cup import load_sidecar

VESSEL_DEFAULTS = {"features": [64, 128, 256, 512], "attention": True, "threshold": 0.5}


class VesselSegmentor:
    """
    Retinal vessel segmentation and analysis engine.

    Extracts the blood vessel tree from fundus images and computes
    quantitative morphometric features used downstream by:
    - A/V Ratio analyzer
    - Tortuosity calculator
    - Fractal dimension analyzer
    - Bifurcation detector
    - Risk prediction model v2
    """

    def __init__(self, model_path: str = None, device: str = None):
        """
        Args:
            model_path: Path to trained U-Net weights (.pth).
                       If None, falls back to classical Frangi filter.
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
        self.threshold = 0.05          # Frangi response threshold
        self.model_info = {"method": "frangi", "weights": None}

        if model_path is not None and os.path.exists(model_path):
            try:
                cfg = load_sidecar(model_path, VESSEL_DEFAULTS)
                self.model = VesselUNet(
                    in_channels=1, out_channels=1,
                    features=list(cfg["features"]),
                    use_attention=bool(cfg.get("attention", True))
                ).to(self.device)
                self.model.load_state_dict(
                    torch.load(model_path, map_location=self.device, weights_only=True)
                )
                self.model.eval()
                self.use_deep_learning = True
                self.threshold = float(cfg.get("threshold", 0.5))
                self.model_info = {"method": "unet", "weights": os.path.basename(model_path),
                                   **{k: cfg[k] for k in ("trained_on", "test_metrics") if k in cfg}}
                print(f"[OK] Vessel U-Net loaded ({os.path.basename(model_path)})")
            except Exception as e:  # corrupt/mismatched weights: say so and use the fallback
                print(f"[WARN] Vessel model could not be loaded ({e}); using Frangi filter")
                self.model, self.use_deep_learning = None, False
        else:
            print("[INFO] No trained vessel model found; using Frangi filter")

    def segment(self, image_bytes: bytes,
                threshold: float = None) -> dict:
        """
        Full vessel segmentation pipeline.

        Args:
            image_bytes: Raw image file bytes (JPG/PNG)
            threshold: Probability threshold for binarization (0-1)

        Returns:
            dict with:
                - binary_mask: np.ndarray (H, W) uint8 — vessel pixels = 255
                - probability_map: np.ndarray (H, W) float32 — [0, 1]
                - skeleton: np.ndarray (H, W) uint8 — thinned centerlines
                - vessel_density: float — fraction of FOV occupied by vessels
                - total_vessel_length_px: int — sum of skeleton pixels
                - branch_points: list[(x, y)] — detected junction points
                - end_points: list[(x, y)] — vessel terminal points
                - overlay_b64: str — base64 encoded visualization
                - mask_b64: str — base64 encoded binary mask
                - stats: dict — summary statistics
        """
        # Preprocess
        prep = self.preprocessor.preprocess_for_vessel_segmentation(
            image_bytes
        )

        if self.use_deep_learning:
            prob_map = self._predict_unet(prep['processed'])
        else:
            prob_map = self._predict_frangi(prep['processed'])

        # Apply FOV mask
        prob_map = prob_map * prep['fov_mask']

        # Binarize with method-appropriate threshold
        effective_threshold = self.threshold if threshold is None else threshold
        binary_mask = (prob_map > effective_threshold).astype(np.uint8)

        # Post-process: remove small connected components (noise)
        binary_mask = self._post_process(binary_mask, min_size=30)

        # Skeletonize for centerline extraction
        skeleton = skeletonize(binary_mask > 0).astype(np.uint8)

        # Extract topological features
        branch_points = self._find_branch_points(skeleton)
        end_points = self._find_end_points(skeleton)

        # Compute vessel density (within FOV only)
        fov_area = prep['fov_mask'].sum()
        vessel_area = binary_mask.sum()
        vessel_density = float(vessel_area / fov_area) if fov_area > 0 else 0.0

        # Total vessel length (sum of skeleton pixels)
        total_length = int(skeleton.sum())

        # Generate visualizations
        overlay_b64 = self._create_overlay(
            prep['original_bgr'], binary_mask, prep['scale_info']
        )
        mask_b64 = self._encode_mask(binary_mask)

        stats = {
            'vessel_density': round(vessel_density * 100, 2),
            'total_vessel_length_px': total_length,
            'num_branch_points': len(branch_points),
            'num_end_points': len(end_points),
            'num_vessel_segments': max(
                len(branch_points) + len(end_points) - 1, 0
            ),
            'method': 'unet' if self.use_deep_learning else 'frangi',
        }

        h_orig, w_orig = prep['original_size']
        return {
            'binary_mask': binary_mask * 255,
            # Same mask in original-image coordinates (padding removed)
            'binary_mask_full': self.preprocessor.unletterbox(
                binary_mask, prep['scale_info'], (h_orig, w_orig)) * 255,
            'scale_info': prep['scale_info'],
            'probability_map': prob_map,
            'skeleton': skeleton * 255,
            'vessel_density': vessel_density,
            'total_vessel_length_px': total_length,
            'branch_points': branch_points,
            'end_points': end_points,
            'overlay_b64': overlay_b64,
            'mask_b64': mask_b64,
            'stats': stats,
        }

    def _predict_unet(self, processed: np.ndarray) -> np.ndarray:
        """Run U-Net inference on preprocessed image."""
        # Convert to tensor: (1, 1, H, W)
        tensor = torch.from_numpy(processed).unsqueeze(0).unsqueeze(0)
        tensor = tensor.to(self.device)

        with torch.no_grad():
            prob_map = self.model(tensor)

        return prob_map.squeeze().cpu().numpy()

    def _predict_frangi(self, processed: np.ndarray) -> np.ndarray:
        """
        Classical vessel enhancement using Frangi vesselness filter.
        Detects tubular structures (vessels) based on eigenvalues
        of the Hessian matrix at multiple scales.

        This is a robust fallback that works without any training data.
        """
        # Multi-scale Frangi filter
        # Scales correspond to vessel widths in pixels
        sigmas = range(1, 8)
        vessel_enhanced = frangi(
            processed,
            sigmas=sigmas,
            alpha=0.5,    # Plate-like structure sensitivity
            beta=0.5,     # Blob-like structure sensitivity
            gamma=15,     # Background noise sensitivity
            black_ridges=False
        )

        # Normalize to [0, 1]
        if vessel_enhanced.max() > 0:
            vessel_enhanced = vessel_enhanced / vessel_enhanced.max()

        return vessel_enhanced.astype(np.float32)

    def _post_process(self, binary_mask: np.ndarray,
                      min_size: int = 50) -> np.ndarray:
        """
        Clean up the binary vessel mask:
        1. Remove small connected components (noise)
        2. Fill small holes in vessels
        3. Morphological closing for continuity
        """
        # Remove small objects (compatible with latest scikit-image)
        try:
            cleaned = remove_small_objects(
                binary_mask.astype(bool), max_size=min_size - 1
            )
        except TypeError:
            cleaned = remove_small_objects(
                binary_mask.astype(bool), min_size=min_size
            )

        # Morphological closing to connect nearby vessel fragments
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        cleaned = cv2.morphologyEx(
            cleaned.astype(np.uint8), cv2.MORPH_CLOSE, kernel
        )

        return cleaned

    def _find_branch_points(self, skeleton: np.ndarray) -> list:
        """
        Find vessel bifurcation/branch points in the skeleton.
        A branch point is a pixel with more than 2 neighbors
        in the 8-connected skeleton.
        """
        # Convolve with a 3x3 kernel of ones
        kernel = np.ones((3, 3), dtype=np.uint8)
        neighbor_count = cv2.filter2D(
            skeleton.astype(np.uint8), -1, kernel
        )
        # Branch point: skeleton pixel with > 2 neighbors (itself + 2+)
        branch_mask = (skeleton > 0) & (neighbor_count > 3)
        points = np.argwhere(branch_mask)
        return [(int(p[1]), int(p[0])) for p in points]  # (x, y)

    def _find_end_points(self, skeleton: np.ndarray) -> list:
        """
        Find vessel end points (terminal points) in the skeleton.
        An end point is a pixel with exactly 1 neighbor.
        """
        kernel = np.ones((3, 3), dtype=np.uint8)
        neighbor_count = cv2.filter2D(
            skeleton.astype(np.uint8), -1, kernel
        )
        # End point: skeleton pixel with exactly 1 neighbor (itself + 1)
        end_mask = (skeleton > 0) & (neighbor_count == 2)
        points = np.argwhere(end_mask)
        return [(int(p[1]), int(p[0])) for p in points]

    def _create_overlay(self, original_bgr: np.ndarray,
                        binary_mask: np.ndarray,
                        scale_info: dict) -> str:
        """
        Create a color overlay of vessels on the original image.
        Vessels are highlighted in bright green.
        """
        # Map mask back to original image dimensions (remove padding first,
        # otherwise vessels are drawn in the wrong place on non-square photos)
        h, w = original_bgr.shape[:2]
        mask_resized = self.preprocessor.unletterbox(binary_mask, scale_info, (h, w))

        # Create overlay
        overlay = original_bgr.copy()
        # Green channel boost where vessels are detected
        vessel_color = np.array([0, 255, 0], dtype=np.uint8)  # Green
        overlay[mask_resized > 0] = (
            overlay[mask_resized > 0] * 0.5 +
            vessel_color * 0.5
        ).astype(np.uint8)

        # Encode to base64
        rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        buffer = io.BytesIO()
        pil_img.save(buffer, format='PNG')
        return base64.b64encode(buffer.getvalue()).decode('utf-8')

    def _encode_mask(self, mask: np.ndarray) -> str:
        """Encode binary mask as base64 PNG."""
        pil_img = Image.fromarray((mask * 255).astype(np.uint8))
        buffer = io.BytesIO()
        pil_img.save(buffer, format='PNG')
        return base64.b64encode(buffer.getvalue()).decode('utf-8')
