import numpy as np
import cv2
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize
from typing import Dict, List, Tuple, Any

class BifurcationAnalyzer:
    """
    Vascular Bifurcation & Branching Geometry Analyzer.
    Analyzes branching angles (bifurcation angle, asymmetry angle),
    Murray's Law optimality ratios (d0^3 = d1^3 + d2^3), and junction geometry.
    """

    def __init__(self, search_radius: int = 10):
        self.search_radius = search_radius

    def analyze(self, binary_vessels: np.ndarray, skeleton: np.ndarray = None) -> Dict[str, Any]:
        """
        Analyzes vessel branching points and computes bio-fluidic optimality metrics.
        
        Args:
            binary_vessels: 2D binary vessel mask.
            skeleton: 2D binary vessel skeleton.
            
        Returns:
            Dict containing junction count, mean branching angle, Murray's ratio, and anomaly flags.
        """
        if binary_vessels is None or binary_vessels.size == 0 or np.sum(binary_vessels > 0) == 0:
            return self._empty_result()

        vessels_bin = (binary_vessels > 0).astype(np.uint8)
        if skeleton is None:
            skel = skeletonize(vessels_bin > 0).astype(np.uint8)
        else:
            skel = (skeleton > 0).astype(np.uint8)

        # Distance transform for local vessel diameter calculation
        dist_transform = distance_transform_edt(vessels_bin)

        # Find bifurcation points (3 neighbors in 3x3 window)
        kernel = np.array([[1, 1, 1], [1, 10, 1], [1, 1, 1]], dtype=np.uint8)
        conv = cv2.filter2D(skel, -1, kernel)
        bif_pts = np.argwhere((conv >= 13) & (skel == 1))

        if len(bif_pts) == 0:
            return self._empty_result()

        branching_angles = []
        murray_ratios = []
        junction_details = []

        for pt in bif_pts:
            cy, cx = pt[0], pt[1]
            
            # Find attached branches in local neighborhood
            branches = self._extract_branches_around_point(skel, cy, cx, self.search_radius)
            if len(branches) < 3:
                continue

            # Sort branches by diameter (main trunk = largest diameter)
            branch_info = []
            for br in branches[:3]:
                # Measure diameter at branch end point
                end_y, end_x = br[-1]
                diam = dist_transform[end_y, end_x] * 2.0
                branch_info.append({"pts": br, "diameter": max(1.0, diam), "vector": (end_x - cx, end_y - cy)})

            branch_info.sort(key=lambda b: b["diameter"], reverse=True)

            d0 = branch_info[0]["diameter"]  # Parent vessel
            d1 = branch_info[1]["diameter"]  # Child branch 1
            d2 = branch_info[2]["diameter"]  # Child branch 2

            # Murray's Law exponent ratio: (d1^3 + d2^3) / d0^3  (Ideal = 1.0)
            murray_ratio = (d1 ** 3 + d2 ** 3) / (d0 ** 3)
            murray_ratios.append(murray_ratio)

            # Compute branching angle between two daughter branches
            v1 = np.array(branch_info[1]["vector"], dtype=float)
            v2 = np.array(branch_info[2]["vector"], dtype=float)

            norm1 = np.linalg.norm(v1)
            norm2 = np.linalg.norm(v2)

            if norm1 > 0 and norm2 > 0:
                cos_theta = np.dot(v1, v2) / (norm1 * norm2)
                cos_theta = np.clip(cos_theta, -1.0, 1.0)
                angle_deg = float(np.degrees(np.arccos(cos_theta)))
                branching_angles.append(angle_deg)

                junction_details.append({
                    "junction_center": (int(cx), int(cy)),
                    "parent_diameter": round(d0, 2),
                    "daughter1_diameter": round(d1, 2),
                    "daughter2_diameter": round(d2, 2),
                    "branching_angle_deg": round(angle_deg, 2),
                    "murray_ratio": round(murray_ratio, 3)
                })

        if not branching_angles:
            return self._empty_result()

        mean_angle = float(np.mean(branching_angles))
        mean_murray = float(np.mean(murray_ratios))

        # Physiological evaluation: Normal bifurcation angle range is 70° to 95°
        if mean_angle < 60.0:
            angle_status = "Acute Branching Angle (Vascular Constriction)"
        elif 65.0 <= mean_angle <= 95.0:
            angle_status = "Optimal Branching Angle (Physiological)"
        else:
            angle_status = "Obtuse Branching Angle (Possible Hypertensive Remodeling)"

        # Murray's Law compliance check (Normal range: 0.85 - 1.25)
        murray_compliance = "Compliant with Fluidic Minimization" if 0.80 <= mean_murray <= 1.30 else "Non-Optimal Shear Stress Geometry"

        return {
            "measurable": True,
            "total_bifurcations_detected": len(bif_pts),
            "analyzed_junctions_count": len(junction_details),
            "mean_branching_angle_deg": round(mean_angle, 2),
            "mean_murray_law_ratio": round(mean_murray, 3),
            "branching_angle_status": angle_status,
            "murray_law_compliance": murray_compliance,
            "sample_bifurcation_details": junction_details[:10]
        }

    def _extract_branches_around_point(self, skel: np.ndarray, cy: int, cx: int, r: int) -> List[List[Tuple[int, int]]]:
        """Extracts candidate branch paths radiating from a central junction point."""
        h, w = skel.shape
        y_min, y_max = max(0, cy - r), min(h, cy + r + 1)
        x_min, x_max = max(0, cx - r), min(w, cx + r + 1)

        sub_skel = skel[y_min:y_max, x_min:x_max].copy()
        local_cy, local_cx = cy - y_min, cx - x_min
        sub_skel[local_cy, local_cx] = 0  # Remove center point to disconnect branches

        num_labels, labels = cv2.connectedComponents(sub_skel, connectivity=8)

        branches = []
        for lbl in range(1, num_labels):
            pts = np.argwhere(labels == lbl)
            if len(pts) >= 3:
                # Convert back to global coordinates
                global_pts = [(int(p[0] + y_min), int(p[1] + x_min)) for p in pts]
                branches.append(global_pts)

        return branches

    def _empty_result(self) -> Dict[str, Any]:
        # Previously returned an "optimal" 75 degrees / Murray ratio 1.0 when no junction was found.
        return {
            "measurable": False,
            "total_bifurcations_detected": 0,
            "analyzed_junctions_count": 0,
            "mean_branching_angle_deg": None,
            "mean_murray_law_ratio": None,
            "branching_angle_status": "Not measurable",
            "murray_law_compliance": "Not measurable",
            "sample_bifurcation_details": []
        }
