"""
Retinal Image Preprocessing Pipeline
======================================
Specialized preprocessing for retinal fundus images before segmentation.
Includes: FOV masking, green channel extraction, CLAHE, normalization,
and standardized resizing for different segmentation models.
"""

import cv2
import numpy as np
from PIL import Image
import io
import os

MEAN_DISC_DIAMETER_MM = 1.8   # typical optic disc diameter
UM_PER_DEGREE = 288.0         # retinal distance per degree of visual angle


def camera_fov_degrees() -> float:
    """Camera field of view in degrees (OCUSCAN_CAMERA_FOV_DEG, default 45)."""
    try:
        return float(os.environ.get("OCUSCAN_CAMERA_FOV_DEG", "45"))
    except ValueError:
        return 45.0


def expected_disc_fraction() -> float:
    """Typical disc diameter as a fraction of the FOV diameter (about 1/7 at 45 degrees, 1/4.8 at 30)."""
    return MEAN_DISC_DIAMETER_MM * 1000.0 / (camera_fov_degrees() * UM_PER_DEGREE)


class RetinalPreprocessor:
    """
    Preprocessing pipeline tailored for retinal fundus image analysis.
    Handles the unique characteristics of fundus images:
    - Circular field-of-view (FOV) with black background
    - Green channel contains highest vessel contrast
    - Non-uniform illumination across the retina
    """

    @staticmethod
    def bytes_to_numpy(image_bytes: bytes) -> np.ndarray:
        """Convert raw bytes to BGR numpy array."""
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not decode image bytes")
        return img

    @staticmethod
    def create_fov_mask(image: np.ndarray, threshold: int = 15) -> np.ndarray:
        """
        Create a binary mask for the Field-of-View (FOV).
        Retinal images are circular — the area outside the retina is black.
        This mask identifies the valid retinal region.

        Args:
            image: BGR image (H, W, 3)
            threshold: Intensity threshold to distinguish retina from background

        Returns:
            Binary mask (H, W) where 1 = retinal region, 0 = background
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # Gaussian blur to smooth noise in dark regions
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        # Adapt the cut-off to the surround: some cameras/JPEG exports lift
        # the black border well above 15, which made the whole frame "retina".
        h, w = gray.shape
        c = max(4, min(h, w) // 20)
        corners = np.concatenate([blurred[:c, :c].ravel(), blurred[:c, -c:].ravel(),
                                  blurred[-c:, :c].ravel(), blurred[-c:, -c:].ravel()])
        surround = float(np.median(corners))
        centre = float(np.median(blurred[h // 4:3 * h // 4, w // 4:3 * w // 4]))
        if centre > surround:
            threshold = max(threshold, surround + max(10.0, 0.25 * (centre - surround)))
        _, mask = cv2.threshold(blurred, threshold, 255, cv2.THRESH_BINARY)

        # Morphological closing to fill small holes
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # Keep only the largest connected component (the retina)
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if contours:
            largest = max(contours, key=cv2.contourArea)
            mask = np.zeros_like(mask)
            cv2.drawContours(mask, [largest], -1, 255, -1)

        return (mask > 0).astype(np.uint8)

    @staticmethod
    def fov_geometry(fov_mask: np.ndarray) -> dict:
        """
        Centre and diameter of the field of view (FOV).
        Sizes elsewhere (expected disc diameter, lesion size limits) are
        expressed relative to this diameter so they hold at any resolution.
        """
        ys, xs = np.nonzero(fov_mask)
        if len(xs) == 0:
            h, w = fov_mask.shape[:2]
            return {"cx": w / 2.0, "cy": h / 2.0, "diameter": float(min(h, w))}
        # Area-equivalent diameter is robust to the flat top/bottom edges
        # that many fundus cameras crop off.
        diameter = 2.0 * np.sqrt(len(xs) / np.pi)
        return {"cx": float(xs.mean()), "cy": float(ys.mean()),
                "diameter": float(diameter)}

    @staticmethod
    def unletterbox(mask: np.ndarray, scale_info: dict,
                    out_hw: tuple) -> np.ndarray:
        """
        Map a mask computed on the padded square canvas back onto an image
        of size out_hw (H, W): crop away the padding first, then resize.
        Stretching the whole padded square (the old behaviour) shifted every
        overlay and exclusion mask on non-square photos.
        """
        y0, x0 = scale_info["y_offset"], scale_info["x_offset"]
        nh, nw = scale_info["new_h"], scale_info["new_w"]
        cropped = mask[y0:y0 + nh, x0:x0 + nw].astype(np.uint8)
        return cv2.resize(cropped, (out_hw[1], out_hw[0]),
                          interpolation=cv2.INTER_NEAREST)

    @staticmethod
    def locate_optic_disc(image_bgr: np.ndarray, fov_mask: np.ndarray) -> dict:
        """
        Find the optic disc centre as the brightest large blob inside the
        retina. The disc is roughly 1/7 of the FOV diameter on a 45-degree
        photo, so the image is blurred at that scale first: small bright
        lesions (exudates) and reflexes cannot win at that blur level.

        Returns centre (x, y), expected disc diameter in px, and a
        prominence score (how much brighter the peak is than the retina,
        in robust standard deviations). Low prominence = disc not visible.
        """
        geo = RetinalPreprocessor.fov_geometry(fov_mask)
        dd = geo["diameter"] * expected_disc_fraction()
        # Red and green both peak at the disc; blue is mostly noise.
        lum = (0.5 * image_bgr[:, :, 2].astype(np.float32) +
               0.5 * image_bgr[:, :, 1].astype(np.float32))
        inner = cv2.erode(fov_mask.astype(np.uint8),
                          cv2.getStructuringElement(
                              cv2.MORPH_ELLIPSE,
                              (int(dd * 0.6) | 1, int(dd * 0.6) | 1)))
        if inner.sum() == 0:
            inner = fov_mask.astype(np.uint8)
        fill = float(np.median(lum[inner > 0]))
        lum_f = np.where(inner > 0, lum, fill)
        sigma = max(dd / 4.0, 1.0)
        blurred = cv2.GaussianBlur(lum_f, (0, 0), sigma)
        blurred[inner == 0] = blurred[inner > 0].min()
        vals = blurred[inner > 0]
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med))) + 1e-6
        # Up to 3 candidate bright spots, at least 1.5 disc diameters apart:
        # a lens reflex or bright lesion can outshine the disc, so a trained
        # disc model can check each candidate.
        work = blurred.copy()
        floor = float(work.min())
        cands = []
        for _ in range(3):
            _, peak, _, loc = cv2.minMaxLoc(work)
            if peak <= floor:
                break
            cands.append({"center": (int(loc[0]), int(loc[1])),
                          "prominence": float((peak - med) / (1.4826 * mad)),
                          "brightness_ratio": float(peak / max(med, 1.0))})
            cv2.circle(work, (int(loc[0]), int(loc[1])), int(1.5 * dd), floor, -1)
        best = cands[0] if cands else {"center": (int(geo["cx"]), int(geo["cy"])), "prominence": 0.0,
                                       "brightness_ratio": 1.0}
        return {"center": best["center"],
                "expected_diameter": float(dd),
                "prominence": best["prominence"],
                "brightness_ratio": best["brightness_ratio"],
                "candidates": cands}

    @staticmethod
    def locate_fovea(image_bgr: np.ndarray, fov_mask: np.ndarray,
                     disc_center: tuple, disc_diameter: float) -> dict:
        """
        Find the fovea: the darkest region about 2-3 disc diameters from the
        disc, roughly level with it. Used to (a) stop the normal dark macula
        being counted as a haemorrhage and (b) tell nasal from temporal
        without trusting the left/right label on the upload.
        """
        green = image_bgr[:, :, 1].astype(np.float32)
        fill = float(np.median(green[fov_mask > 0])) if fov_mask.sum() else 0.0
        green_f = np.where(fov_mask > 0, green, fill)
        blurred = cv2.GaussianBlur(green_f, (0, 0), max(disc_diameter / 3.0, 1.0))
        h, w = green.shape
        yy, xx = np.mgrid[0:h, 0:w]
        dx = xx - disc_center[0]
        dy = yy - disc_center[1]
        dist = np.sqrt(dx ** 2 + dy ** 2)
        band = ((dist > 1.8 * disc_diameter) & (dist < 3.4 * disc_diameter) &
                (np.abs(dy) < 1.0 * disc_diameter) & (fov_mask > 0))
        if band.sum() == 0:
            return {"center": None, "found": False}
        cand = np.where(band, blurred, np.inf)
        y, x = np.unravel_index(np.argmin(cand), cand.shape)
        return {"center": (int(x), int(y)), "found": True}

    @staticmethod
    def extract_green_channel(image: np.ndarray) -> np.ndarray:
        """
        Extract the green channel from a BGR image.
        The green channel provides the highest contrast between
        blood vessels and background in retinal fundus images.
        """
        return image[:, :, 1]

    @staticmethod
    def apply_clahe(image: np.ndarray, clip_limit: float = 2.0,
                    grid_size: tuple = (8, 8)) -> np.ndarray:
        """
        Apply Contrast Limited Adaptive Histogram Equalization.
        Handles non-uniform illumination across the retina.

        Args:
            image: Grayscale image (H, W)
            clip_limit: Contrast limiting threshold
            grid_size: Size of contextual regions for CLAHE

        Returns:
            CLAHE-enhanced grayscale image
        """
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
        return clahe.apply(image)

    @staticmethod
    def normalize_illumination(image: np.ndarray,
                               kernel_size: int = 51) -> np.ndarray:
        """
        Normalize non-uniform illumination using background estimation.
        Estimates the background illumination with a large Gaussian blur,
        then subtracts it to produce even lighting.

        Args:
            image: Grayscale image (H, W)
            kernel_size: Size of Gaussian kernel (must be odd)

        Returns:
            Illumination-normalized grayscale image
        """
        # Estimate background illumination
        background = cv2.GaussianBlur(
            image, (kernel_size, kernel_size), 0
        )
        # Subtract background and rescale
        normalized = cv2.subtract(background, image)
        normalized = cv2.normalize(
            normalized, None, 0, 255, cv2.NORM_MINMAX
        )
        return normalized

    @staticmethod
    def standardize_size(image: np.ndarray, target_size: int = 512,
                         interpolation=cv2.INTER_LINEAR) -> np.ndarray:
        """
        Resize image to a square target size while preserving aspect ratio
        by padding with zeros (black).

        Args:
            image: Input image (H, W) or (H, W, C)
            target_size: Target dimension (square output)
            interpolation: OpenCV interpolation method

        Returns:
            Resized and padded image
        """
        h, w = image.shape[:2]
        scale = target_size / max(h, w)
        new_h, new_w = int(h * scale), int(w * scale)

        resized = cv2.resize(image, (new_w, new_h),
                             interpolation=interpolation)

        # Pad to make square
        if len(image.shape) == 3:
            padded = np.zeros((target_size, target_size, image.shape[2]),
                              dtype=image.dtype)
        else:
            padded = np.zeros((target_size, target_size), dtype=image.dtype)

        y_offset = (target_size - new_h) // 2
        x_offset = (target_size - new_w) // 2
        padded[y_offset:y_offset + new_h,
               x_offset:x_offset + new_w] = resized

        return padded

    def preprocess_for_vessel_segmentation(
        self, image_bytes: bytes, target_size: int = 512
    ) -> dict:
        """
        Full preprocessing pipeline for vessel segmentation.

        Pipeline:
        1. Decode image bytes → BGR
        2. Create FOV mask
        3. Extract green channel (highest vessel contrast)
        4. Apply CLAHE for contrast enhancement
        5. Normalize illumination
        6. Standardize size to target_size × target_size
        7. Normalize pixel values to [0, 1]

        Returns:
            dict with:
                - processed: np.ndarray (H, W) float32 [0, 1]
                - fov_mask: np.ndarray (H, W) binary
                - original_bgr: np.ndarray (H, W, 3)
                - original_size: tuple (H, W)
                - scale_info: dict (for mapping results back)
        """
        # Step 1: Decode
        bgr = self.bytes_to_numpy(image_bytes)
        original_size = bgr.shape[:2]

        # Step 2: FOV mask
        fov_mask = self.create_fov_mask(bgr)

        # Step 3: Green channel
        green = self.extract_green_channel(bgr)

        # Step 4: CLAHE
        enhanced = self.apply_clahe(green)

        # Step 5: Illumination normalization
        normalized = self.normalize_illumination(enhanced)

        # Apply FOV mask (zero out background)
        normalized = normalized * fov_mask

        # Step 6: Standardize size
        processed = self.standardize_size(normalized, target_size)
        fov_resized = self.standardize_size(
            (fov_mask * 255).astype(np.uint8), target_size,
            cv2.INTER_NEAREST
        )

        # Step 7: Normalize to [0, 1]
        processed = processed.astype(np.float32) / 255.0

        # Compute scale info for mapping back
        h, w = original_size
        scale = target_size / max(h, w)
        new_h, new_w = int(h * scale), int(w * scale)
        y_offset = (target_size - new_h) // 2
        x_offset = (target_size - new_w) // 2

        return {
            'processed': processed,
            'fov_mask': (fov_resized > 127).astype(np.uint8),
            'original_bgr': bgr,
            'original_size': original_size,
            'scale_info': {
                'scale': scale,
                'y_offset': y_offset,
                'x_offset': x_offset,
                'new_h': new_h,
                'new_w': new_w,
            }
        }

    def preprocess_for_optic_disc(
        self, image_bytes: bytes, target_size: int = 512
    ) -> dict:
        """
        Preprocessing pipeline for optic disc/cup segmentation.
        Uses full RGB (converted to LAB for CLAHE) to preserve
        color cues that distinguish disc from cup.

        Returns:
            dict with processed RGB image and metadata
        """
        bgr = self.bytes_to_numpy(image_bytes)
        original_size = bgr.shape[:2]

        # Apply CLAHE on L channel of LAB color space
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        l_enhanced = self.apply_clahe(l_channel, clip_limit=3.0)
        lab_enhanced = cv2.merge([l_enhanced, a_channel, b_channel])
        rgb_enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2RGB)

        # Standardize size
        processed = self.standardize_size(rgb_enhanced, target_size)

        # Normalize to [0, 1]
        processed = processed.astype(np.float32) / 255.0

        fov_mask = self.create_fov_mask(bgr)
        fov_resized = self.standardize_size(
            (fov_mask * 255).astype(np.uint8), target_size,
            cv2.INTER_NEAREST
        )

        h, w = original_size
        scale = target_size / max(h, w)
        new_h, new_w = int(h * scale), int(w * scale)
        y_offset = (target_size - new_h) // 2
        x_offset = (target_size - new_w) // 2

        return {
            'processed': processed,
            'fov_mask': (fov_resized > 127).astype(np.uint8),
            'original_bgr': bgr,
            'original_size': original_size,
            'scale_info': {
                'scale': scale,
                'y_offset': y_offset,
                'x_offset': x_offset,
                'new_h': new_h,
                'new_w': new_w,
            }
        }
