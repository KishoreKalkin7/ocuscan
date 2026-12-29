import numpy as np
from typing import Dict, Any, List

class FractalAnalyzer:
    """
    Box-counting Fractal Dimension (Df) Analyzer for Retinal Vascular Networks.
    Computes global structural complexity, vessel density, and vascular branching density.
    """

    def __init__(self, min_box_size: int = 2, max_box_size: int = 64):
        self.min_box_size = min_box_size
        self.max_box_size = max_box_size

    def analyze(self, binary_vessels: np.ndarray) -> Dict[str, Any]:
        """
        Computes the Minkowski-Bouligand (box-counting) fractal dimension Df.
        
        Args:
            binary_vessels: 2D boolean or uint8 binary vessel mask.
            
        Returns:
            Dict containing Df, R-squared linear fit, vessel density, and clinical interpretation.
        """
        if binary_vessels is None or binary_vessels.size == 0 or np.sum(binary_vessels > 0) == 0:
            return self._empty_result()

        vessels_bin = (binary_vessels > 0)
        h, w = vessels_bin.shape

        # Compute Vessel Density
        total_pixels = h * w
        vessel_pixels = np.sum(vessels_bin)
        vessel_density = float(vessel_pixels / total_pixels)

        # Generate box sizes (powers of 2)
        max_power = int(np.floor(np.log2(min(h, w) // 2)))
        box_sizes = [2 ** i for i in range(1, max_power + 1) if 2 ** i >= self.min_box_size and 2 ** i <= self.max_box_size]

        if len(box_sizes) < 3:
            box_sizes = [2, 4, 8, 16, 32]

        counts = []
        for box_size in box_sizes:
            count = self._count_boxes(vessels_bin, box_size)
            counts.append(count)

        counts = np.array(counts)
        box_sizes = np.array(box_sizes)

        # Filter out 0 counts to prevent log(0)
        valid = counts > 0
        if np.sum(valid) < 3:
            return self._empty_result()

        log_box_inv = np.log(1.0 / box_sizes[valid])
        log_counts = np.log(counts[valid])

        # Perform Linear Regression: log(N) = Df * log(1/s) + c
        poly, cov = np.polyfit(log_box_inv, log_counts, 1, cov=True)
        fractal_dim = float(poly[0])

        # Compute R^2 fit quality
        fit_vals = poly[0] * log_box_inv + poly[1]
        y_mean = np.mean(log_counts)
        ss_tot = np.sum((log_counts - y_mean) ** 2)
        ss_res = np.sum((log_counts - fit_vals) ** 2)
        r_squared = float(1.0 - (ss_res / ss_tot)) if ss_tot > 0 else 1.0

        # Clinical interpretation of Fractal Dimension (Df)
        # Normal retinal vessel Df is typically between 1.40 and 1.50
        if fractal_dim < 1.35:
            complexity_status = "Vascular Rarefaction / Loss"
            clinical_risk = "Elevated risk of Diabetic Retinopathy progression or Ischemia"
        elif 1.35 <= fractal_dim <= 1.52:
            complexity_status = "Normal Vascular Architecture"
            clinical_risk = "Low Risk / Standard Microvascular Pattern"
        else:
            complexity_status = "Hyper-vascularization / Neovascularization"
            clinical_risk = "Possible Proliferative Retinopathy or Vasoproliferation"

        return {
            "measurable": True,
            "fractal_dimension": round(fractal_dim, 4),
            "r_squared": round(r_squared, 4),
            "vessel_density": round(vessel_density, 4),
            "vessel_coverage_percent": round(vessel_density * 100, 2),
            "complexity_status": complexity_status,
            "clinical_risk_indicator": clinical_risk,
            "box_sizes_evaluated": box_sizes.tolist(),
            "box_counts": counts.tolist()
        }

    def _count_boxes(self, binary_img: np.ndarray, box_size: int) -> int:
        """Counts how many boxes of size box_size contain at least 1 vessel pixel."""
        h, w = binary_img.shape
        # Pad image to be divisible by box_size
        pad_h = (box_size - (h % box_size)) % box_size
        pad_w = (box_size - (w % box_size)) % box_size

        if pad_h > 0 or pad_w > 0:
            padded = np.pad(binary_img, ((0, pad_h), (0, pad_w)), mode='constant', constant_values=False)
        else:
            padded = binary_img

        ph, pw = padded.shape
        # Reshape into non-overlapping boxes
        blocks = padded.reshape(ph // box_size, box_size, pw // box_size, box_size)
        # Check if any pixel in each box is True
        box_has_vessel = np.any(blocks, axis=(1, 3))
        return int(np.sum(box_has_vessel))

    def _empty_result(self) -> Dict[str, Any]:
        # Previously returned Df = 1.40 (a "normal" value) when nothing could be measured.
        return {
            "measurable": False,
            "fractal_dimension": None,
            "r_squared": None,
            "vessel_density": 0.0,
            "vessel_coverage_percent": 0.0,
            "complexity_status": "Indeterminate",
            "clinical_risk_indicator": "Insufficient vessel pixels for analysis",
            "box_sizes_evaluated": [],
            "box_counts": []
        }
