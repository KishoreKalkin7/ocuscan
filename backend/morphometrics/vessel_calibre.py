"""
Retinal vessel calibre: artery/vein classification, CRAE, CRVE and AVR.

Replaces the old "AVR = 0.70 - (tortuosity - 1) * 0.8" formula, which was not
a measurement at all.

Method (classical, no trained model):
  1. Measurement zone: "zone B", the ring 0.5-1.0 disc diameters from the
     optic disc margin (as used by ARIC/Blue Mountains/IVAN-style grading).
  2. Vessels are sampled where they cross five concentric circles inside
     zone B; crossings are linked from circle to circle so each vessel is
     counted once.
  3. Width: measured on the photo itself (not the coarse mask) as the
     full width at half depth of the green-channel intensity profile across
     the vessel, at each circle crossing; the median is used.
  4. Artery or vein: within each image, veins are darker (especially in the
     red channel) and wider; arteries are lighter red. Segments are split
     into two groups by 2-means on [red darkness, green darkness, width],
     and the darker group is called veins.
  5. CRAE / CRVE: revised Knudtson formulas on up to the six widest
     arterioles and venules (Knudtson et al., Curr Eye Res 2003):
        arterioles  w = 0.88 * sqrt(w1^2 + w2^2)
        venules     w = 0.95 * sqrt(w1^2 + w2^2)
     AVR = CRAE / CRVE.
  6. Units: micrometres, from the camera field of view (default 45 degrees)
     at ~288 micrometres of retina per degree. This is approximate:
     refraction and axial length change the true scale by roughly +-10-15%.

Limitations: classical A/V labelling is error-prone (crossings, central
reflex, poor contrast). Results report how many vessels of each kind were
used and a quality flag; AVR is withheld when there are too few. It must be
validated against graded data (e.g. RAV, RITE, HRF-AV) before clinical use.
"""
import base64
import os
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

from segmentation.preprocessing import UM_PER_DEGREE, camera_fov_degrees  # one definition for the whole app


def microns_per_pixel(fov_diameter_px: float, fov_degrees: float = None) -> Optional[float]:
    """Approximate image scale from the field-of-view diameter."""
    if not fov_diameter_px or fov_diameter_px <= 0:
        return None
    return (fov_degrees or camera_fov_degrees()) * UM_PER_DEGREE / float(fov_diameter_px)


def knudtson(widths: List[float], k: float) -> Optional[float]:
    """Revised Knudtson summary calibre of up to the six widest vessels."""
    w = sorted([x for x in widths if x and x > 0], reverse=True)[:6]
    if not w:
        return None
    while len(w) > 1:
        merged = []
        while len(w) > 1:
            a, b = w.pop(0), w.pop(-1)  # largest with smallest
            merged.append(k * np.sqrt(a * a + b * b))
        if w:  # odd count: middle vessel carried to the next round
            merged.append(w.pop())
        w = sorted(merged, reverse=True)
    return float(w[0])


class VesselCalibreAnalyzer:
    MIN_VESSELS_PER_CLASS = 3
    GOOD_VESSELS_PER_CLASS = 6
    MAX_SEGMENTS = 14

    def analyze(self, image_bgr: np.ndarray, vessel_mask: np.ndarray,
                disc_center: Optional[Tuple[int, int]], disc_diameter: Optional[float],
                um_per_px: Optional[float]) -> Dict[str, Any]:
        if (image_bgr is None or vessel_mask is None or disc_center is None
                or not disc_diameter or vessel_mask.shape[:2] != image_bgr.shape[:2]):
            return self._not_measurable("Optic disc or vessel map not available, so zone B cannot be placed.")

        dd = float(disc_diameter)
        cx, cy = disc_center  # zone B: radius dd to 1.5 dd (0.5-1.0 DD from the disc margin)

        vessels = vessel_mask > 0
        green = cv2.GaussianBlur(image_bgr[:, :, 1].astype(np.float32), (0, 0), 1.0)
        red = cv2.GaussianBlur(image_bgr[:, :, 2].astype(np.float32), (0, 0), 1.0)

        # Sample vessels where they cross concentric circles inside zone B,
        # then link crossings across circles by angle, so every vessel is
        # counted once (splitting the skeleton at junctions counted some
        # vessels twice and made the ratio unstable).
        radii = np.linspace(1.05 * dd, 1.45 * dd, 5)
        rings = [self._ring_crossings(vessels, (cx, cy), r) for r in radii]
        chains = self._link(rings, radii)
        min_hits = 3
        segments = []
        for chain in chains:
            if len(chain) < min_hits:
                continue
            seg = self._measure_chain(chain, (cx, cy), green, red)
            if seg is not None:
                segments.append(seg)

        if len(segments) < 2 * self.MIN_VESSELS_PER_CLASS:
            return self._not_measurable(f"Only {len(segments)} measurable vessel(s) cross zone B.",
                                        segments_found=len(segments))

        # Reject implausible widths (two touching vessels measured as one).
        widths = np.array([s["width_px"] for s in segments])
        med = float(np.median(widths))
        segments = [s for s in segments if s["width_px"] <= 2.2 * med]

        # Classify among the major vessels only: Knudtson uses the six widest
        # of each kind, and small branches add noise to the artery/vein split.
        segments = sorted(segments, key=lambda s: s["width_px"], reverse=True)[:self.MAX_SEGMENTS]
        labels_av = self._classify(segments, cy)
        arteries = [s for s, lab in zip(segments, labels_av) if lab == "artery"]
        veins = [s for s, lab in zip(segments, labels_av) if lab == "vein"]
        scale = um_per_px or 1.0
        unit = "um" if um_per_px else "px"
        a_w = [s["width_px"] * scale for s in arteries]
        v_w = [s["width_px"] * scale for s in veins]

        n_a, n_v = len(a_w), len(v_w)
        overlay = self._overlay(image_bgr, arteries, veins, (cx, cy), dd)
        base = {
            "unit": unit,
            "um_per_px": None if um_per_px is None else round(um_per_px, 3),
            "arterioles_used": min(n_a, 6),
            "venules_used": min(n_v, 6),
            "segments_found": len(segments),
            "overlay_b64": overlay,
            "method": "classical: FWHM width + 2-means artery/vein split, revised Knudtson",
        }
        if n_a < self.MIN_VESSELS_PER_CLASS or n_v < self.MIN_VESSELS_PER_CLASS:
            return {**base, **self._not_measurable(
                f"Too few vessels of one kind ({n_a} arterioles, {n_v} venules; need {self.MIN_VESSELS_PER_CLASS}+ each).")}

        crae, crve = knudtson(a_w, 0.88), knudtson(v_w, 0.95)
        avr = crae / crve if crae and crve else None
        quality = "good" if min(n_a, n_v) >= self.GOOD_VESSELS_PER_CLASS else "limited"
        return {**base,
                "measurable": avr is not None,
                "crae": None if crae is None else round(crae, 1),
                "crve": None if crve is None else round(crve, 1),
                "avr": None if avr is None else round(avr, 3),
                "quality": quality,
                "note": ("Estimated automatically; artery/vein labels are not validated. "
                         + ("" if quality == "good" else "Fewer than 6 vessels of one kind: lower reliability. "))
                .strip()}

    # ------------------------------------------------------------------
    @staticmethod
    def _ring_crossings(vessels: np.ndarray, centre, r: float):
        """Angular runs where a circle of radius r crosses the vessel mask: (angle, run_px, x, y)."""
        h, w = vessels.shape
        n = max(64, int(2 * np.pi * r / 0.5))
        th = np.linspace(-np.pi, np.pi, n, endpoint=False)
        xs = centre[0] + r * np.cos(th)
        ys = centre[1] + r * np.sin(th)
        inside = (xs >= 0) & (xs < w - 1) & (ys >= 0) & (ys < h - 1)
        on = np.zeros(n, bool)
        on[inside] = vessels[ys[inside].astype(int), xs[inside].astype(int)]
        if on.all() or not on.any():
            return []
        start = int(np.argmin(on))  # rotate so the sequence starts off-vessel
        on_r = np.roll(on, -start)
        out, i = [], 0
        while i < n:
            if on_r[i]:
                j = i
                while j < n and on_r[j]:
                    j += 1
                mid = (start + (i + j - 1) / 2.0) % n
                ang = -np.pi + 2 * np.pi * mid / n
                run_px = (j - i) * 2 * np.pi * r / n
                if run_px >= 1.5:
                    out.append((ang, run_px, centre[0] + r * np.cos(ang), centre[1] + r * np.sin(ang)))
                i = j
            else:
                i += 1
        return out

    @staticmethod
    def _link(rings, radii):
        """Chain crossings on successive circles whose arc positions are close."""
        chains = []
        active = []
        for k, ring in enumerate(rings):
            used = set()
            new_active = []
            for chain in active:
                last = chain[-1]
                best, best_d = None, None
                for idx, c in enumerate(ring):
                    if idx in used:
                        continue
                    d = np.hypot(c[2] - last[2], c[3] - last[3])
                    # circles are dr apart; allow for vessels running obliquely
                    if d <= 1.7 * (radii[1] - radii[0]) + 3 and (best_d is None or d < best_d):
                        best, best_d = idx, d
                if best is not None:
                    used.add(best)
                    chain.append(ring[best])
                    new_active.append(chain)
                else:
                    chains.append(chain)
            for idx, c in enumerate(ring):
                if idx not in used:
                    new_active.append([c])
            active = new_active
        return chains + active

    def _measure_chain(self, chain, centre, green, red) -> Optional[Dict[str, Any]]:
        pts = np.array([[c[2], c[3]] for c in chain], dtype=np.float32)
        if len(pts) >= 2:
            d = pts[-1] - pts[0]
        else:
            d = pts[0] - np.array(centre, np.float32)
        direction = d / (np.linalg.norm(d) + 1e-6)
        normal = np.array([-direction[1], direction[0]])
        half_mask = float(np.median([c[1] for c in chain])) / 2.0
        half_len = max(8.0, 3.0 * half_mask + 4.0)
        offsets = np.arange(-half_len, half_len + 0.01, 0.5)
        widths, g_dark, r_dark = [], [], []
        for px, py in pts:
            lx = px + offsets * normal[0]
            ly = py + offsets * normal[1]
            prof_g = map_coordinates(green, [ly, lx], order=1, mode="nearest")
            prof_r = map_coordinates(red, [ly, lx], order=1, mode="nearest")
            res = self._fwhm(prof_g, offsets)
            if res is None:
                continue
            width, bg, depth_frac = res
            widths.append(width)
            g_dark.append(depth_frac)
            edge = max(2, len(prof_r) // 6)
            bg_r = float(np.median(np.concatenate([prof_r[:edge], prof_r[-edge:]])))
            centre_r = float(prof_r[len(prof_r) // 2 - 2: len(prof_r) // 2 + 3].min())
            r_dark.append(max(0.0, 1.0 - centre_r / max(bg_r, 1.0)))
        if len(widths) < 2:
            return None
        xs = pts[:, 0].astype(int)
        ys = pts[:, 1].astype(int)
        return {"width_px": float(np.median(widths)),
                "green_darkness": float(np.median(g_dark)),
                "red_darkness": float(np.median(r_dark)),
                "points": (xs, ys)}

    @staticmethod
    def _fwhm(profile: np.ndarray, offsets: np.ndarray):
        """Full width at half depth of a dark dip centred near offset 0."""
        edge = max(2, len(profile) // 6)
        bg = float(np.median(np.concatenate([profile[:edge], profile[-edge:]])))
        mid = len(profile) // 2
        win = slice(max(0, mid - len(profile) // 4), min(len(profile), mid + len(profile) // 4))
        k = win.start + int(np.argmin(profile[win]))
        vmin = float(profile[k])
        depth = bg - vmin
        if depth <= 3.0 or bg <= 0:  # too faint to measure
            return None
        half = vmin + depth / 2.0

        def crossing(step):
            i = k
            while 0 < i < len(profile) - 1 and profile[i] < half:
                # Stop at a local maximum below half depth: the profile is
                # dipping into a neighbouring vessel, so this one's edge is
                # ambiguous (two touching vessels must not count as one wide one).
                if profile[i + step] < profile[i] - 1.0 and i != k:
                    return None
                i += step
            if profile[i] < half:
                return None
            j = i - step  # interpolate between j (below) and i (above)
            f = (half - profile[j]) / max(profile[i] - profile[j], 1e-6)
            return offsets[j] + f * (offsets[i] - offsets[j])

        left, right = crossing(-1), crossing(1)
        if left is None or right is None:
            return None
        return float(right - left), bg, depth / bg

    @staticmethod
    def _classify(segments: List[Dict[str, Any]], disc_cy: float = None) -> List[str]:
        """
        Artery or vein by 2-means on [red darkness, green darkness, width];
        the darker cluster is called veins. Features are standardised within
        each half of the image (above / below the disc), because uneven
        illumination makes every vessel in a darker half look "vein-like".
        """
        feats = np.array([[s["red_darkness"], s["green_darkness"], s["width_px"]] for s in segments], float)
        z = np.zeros_like(feats)
        if disc_cy is not None:
            upper = np.array([float(np.mean(s["points"][1])) < disc_cy for s in segments])
            groups = [g for g in (upper, ~upper) if g.sum() >= 3]
            if len(groups) == 2:
                for g in groups:
                    z[g] = (feats[g] - feats[g].mean(axis=0)) / (feats[g].std(axis=0) + 1e-6)
            else:
                z = (feats - feats.mean(axis=0)) / (feats.std(axis=0) + 1e-6)
        else:
            z = (feats - feats.mean(axis=0)) / (feats.std(axis=0) + 1e-6)
        z *= np.array([2.0, 1.0, 0.6])  # red-channel darkness is the most reliable A/V cue
        score = z.sum(axis=1)
        c = np.array([z[np.argmin(score)], z[np.argmax(score)]])
        assign = np.zeros(len(z), dtype=int)
        for it in range(20):
            d = ((z[:, None, :] - c[None, :, :]) ** 2).sum(axis=2)
            new = d.argmin(axis=1)
            if it > 0 and (new == assign).all():
                break
            assign = new
            for k in (0, 1):
                if (assign == k).any():
                    c[k] = z[assign == k].mean(axis=0)
        vein_cluster = int(np.argmax([score[assign == k].mean() if (assign == k).any() else -np.inf for k in (0, 1)]))
        return ["vein" if a == vein_cluster else "artery" for a in assign]

    @staticmethod
    def _overlay(image_bgr, arteries, veins, centre, dd) -> str:
        out = image_bgr.copy()
        for segs, col in ((arteries, (0, 0, 255)), (veins, (255, 80, 0))):
            for s in segs:
                xs, ys = s["points"]
                for x, y in zip(xs, ys):
                    cv2.circle(out, (int(x), int(y)), 4, col, -1)
        for r in (dd, 1.5 * dd):
            cv2.circle(out, (int(centre[0]), int(centre[1])), int(r), (255, 255, 255), 1)
        ok, buf = cv2.imencode(".png", out)
        return base64.b64encode(buf).decode("utf-8")

    @staticmethod
    def _not_measurable(reason: str, **extra) -> Dict[str, Any]:
        return {"measurable": False, "crae": None, "crve": None, "avr": None,
                "quality": "not measurable", "note": reason, **extra}
