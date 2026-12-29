import numpy as np
import cv2
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize
from typing import Dict, List, Tuple, Any

class TortuosityAnalyzer:
    """
    Quantitative Retinal Vessel Tortuosity Analyzer.
    Calculates Arc-to-Chord ratio, Integral Curvature, and Distance Factor
    for individual vessel segments and the global vascular network.
    """

    def __init__(self, min_segment_length: int = 15):
        self.min_segment_length = min_segment_length

    def analyze(self, binary_vessels: np.ndarray, skeleton: np.ndarray = None) -> Dict[str, Any]:
        """
        Main entry point for vessel tortuosity analysis.
        
        Args:
            binary_vessels: 2D boolean or uint8 binary mask of segmented vessels.
            skeleton: 2D boolean skeleton mask (optional, computed if None).
            
        Returns:
            Dict containing global & segment-level tortuosity metrics.
        """
        if binary_vessels is None or binary_vessels.size == 0:
            return self._empty_result()

        vessels_bin = (binary_vessels > 0).astype(np.uint8)
        if skeleton is None:
            skeleton = skeletonize(vessels_bin > 0)
        else:
            skeleton = (skeleton > 0)

        # Extract vessel segments from skeleton
        segments = self._extract_vessel_segments(skeleton)

        if not segments:
            return self._empty_result()

        arc_to_chord_ratios = []
        integral_curvatures = []
        distance_factors = []
        segment_details = []

        for seg in segments:
            if len(seg) < self.min_segment_length:
                continue

            arc_len = self._compute_arc_length(seg)
            chord_len = self._compute_chord_length(seg)
            arc_chord_ratio = arc_len / chord_len if chord_len > 0 else 1.0
            
            curv = self._compute_integral_curvature(seg)
            dist_factor = (arc_len - chord_len) / chord_len if chord_len > 0 else 0.0

            arc_to_chord_ratios.append(arc_chord_ratio)
            integral_curvatures.append(curv)
            distance_factors.append(dist_factor)

            segment_details.append({
                "length": round(arc_len, 2),
                "chord_length": round(chord_len, 2),
                "arc_to_chord_ratio": round(arc_chord_ratio, 4),
                "integral_curvature": round(curv, 4),
                "distance_factor": round(dist_factor, 4),
                "start_point": (int(seg[0][0]), int(seg[0][1])),
                "end_point": (int(seg[-1][0]), int(seg[-1][1]))
            })

        if not arc_to_chord_ratios:
            return self._empty_result()

        mean_arc_chord = float(np.mean(arc_to_chord_ratios))
        max_arc_chord = float(np.max(arc_to_chord_ratios))
        mean_curvature = float(np.mean(integral_curvatures))
        mean_dist_factor = float(np.mean(distance_factors))

        # Tortuosity Index Classification
        if mean_arc_chord < 1.05:
            severity = "Normal"
            score = round((mean_arc_chord - 1.0) * 20, 2)
        elif mean_arc_chord < 1.15:
            severity = "Mild Tortuosity"
            score = round(1.0 + (mean_arc_chord - 1.05) * 40, 2)
        elif mean_arc_chord < 1.30:
            severity = "Moderate Tortuosity"
            score = round(5.0 + (mean_arc_chord - 1.15) * 25, 2)
        else:
            severity = "Severe Tortuosity"
            score = round(min(10.0, 8.8 + (mean_arc_chord - 1.30) * 10), 2)

        return {
            "measurable": True,
            "mean_arc_to_chord_ratio": round(mean_arc_chord, 4),
            "max_arc_to_chord_ratio": round(max_arc_chord, 4),
            "mean_integral_curvature": round(mean_curvature, 4),
            "mean_distance_factor": round(mean_dist_factor, 4),
            "tortuosity_severity": severity,
            "tortuosity_score": min(10.0, max(0.0, score)),
            "analyzed_segments_count": len(segment_details),
            "segment_details": segment_details[:20]  # Top 20 segments for reporting
        }

    def _extract_vessel_segments(self, skeleton: np.ndarray) -> List[List[Tuple[int, int]]]:
        """Simple branch-point splitting graph extraction from skeleton."""
        skel_pts = np.argwhere(skeleton)
        if len(skel_pts) == 0:
            return []

        # Find junction/branch points using 3x3 convolution
        kernel = np.array([[1, 1, 1], [1, 10, 1], [1, 1, 1]], dtype=np.uint8)
        skel_uint = skeleton.astype(np.uint8)
        conv = cv2.filter2D(skel_uint, -1, kernel)

        # Neighbor counts: conv value - 10
        # Junctions: neighbor count >= 3 (conv >= 13)
        # Endpoints: neighbor count == 1 (conv == 11)
        junctions = (conv >= 13) & skeleton

        # Remove junction points to split skeleton into distinct paths
        split_skel = skeleton & (~junctions)

        num_labels, labels = cv2.connectedComponents(split_skel.astype(np.uint8), connectivity=8)

        segments = []
        for lbl in range(1, num_labels):
            pts = np.argwhere(labels == lbl)
            if len(pts) >= self.min_segment_length:
                # Sort points sequentially along path
                sorted_pts = self._order_points(pts)
                segments.append(sorted_pts)

        return segments

    def _order_points(self, points: np.ndarray) -> List[Tuple[int, int]]:
        """Orders unsorted coordinates into a continuous sequential spatial curve."""
        pts = list(map(tuple, points))
        if not pts:
            return []

        # Pick point with minimum x as starting seed
        start = min(pts, key=lambda p: (p[0], p[1]))
        ordered = [start]
        pts.remove(start)

        curr = start
        while pts:
            # Find nearest neighbor in remaining points
            nearest = min(pts, key=lambda p: (p[0] - curr[0]) ** 2 + (p[1] - curr[1]) ** 2)
            dist_sq = (nearest[0] - curr[0]) ** 2 + (nearest[1] - curr[1]) ** 2
            if dist_sq > 18:  # Beyond 3x3 distance threshold -> broken path
                break
            ordered.append(nearest)
            pts.remove(nearest)
            curr = nearest

        return ordered

    def _compute_arc_length(self, points: List[Tuple[int, int]]) -> float:
        """Calculates exact Euclidean path length along ordered vessel segment."""
        if len(points) < 2:
            return 0.0
        pts = np.array(points)
        diffs = np.diff(pts, axis=0)
        distances = np.sqrt(np.sum(diffs ** 2, axis=1))
        return float(np.sum(distances))

    def _compute_chord_length(self, points: List[Tuple[int, int]]) -> float:
        """Calculates straight-line distance from start to end of segment."""
        if len(points) < 2:
            return 0.0
        p_start = np.array(points[0])
        p_end = np.array(points[-1])
        return float(np.linalg.norm(p_end - p_start))

    def _compute_integral_curvature(self, points: List[Tuple[int, int]]) -> float:
        """Computes integral of absolute curvature along the curve."""
        if len(points) < 5:
            return 0.0
        pts = np.array(points, dtype=np.float64)
        
        # Smooth coordinates with Gaussian filter to reduce discrete pixel noise
        dx = np.gradient(pts[:, 0])
        dy = np.gradient(pts[:, 1])
        ddx = np.gradient(dx)
        ddy = np.gradient(dy)

        num = np.abs(dx * ddy - dy * ddx)
        den = (dx ** 2 + dy ** 2) ** 1.5
        den[den == 0] = 1e-6

        curvature = num / den
        return float(np.sum(curvature))

    def _empty_result(self) -> Dict[str, Any]:
        # No vessel segments long enough to measure: report that, rather
        # than a perfectly straight "Normal" 1.0 that looks like a result.
        return {
            "measurable": False,
            "mean_arc_to_chord_ratio": None,
            "max_arc_to_chord_ratio": None,
            "mean_integral_curvature": None,
            "mean_distance_factor": None,
            "tortuosity_severity": "Not measurable",
            "tortuosity_score": None,
            "analyzed_segments_count": 0,
            "segment_details": []
        }
