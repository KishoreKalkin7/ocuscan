import numpy as np
import cv2
import base64
from typing import Dict, Any, Tuple, Optional

from .preprocessing import RetinalPreprocessor, expected_disc_fraction


class LesionDetector:
    """
    Classical retinal lesion detector (no trained model).

    Detects and counts:
      1. Microaneurysms (MAs)   - tiny dark-red dots
      2. Haemorrhages (HEs)     - larger dark-red blots
      3. Hard exudates (EXs)    - sharp, yellow, bright deposits
      4. Cotton wool spots (CWS)- paler, whiter, fluffier bright patches

    How it avoids firing on normal anatomy (the old version used fixed
    brightness cut-offs on the whole frame and flagged 100+ "lesions" on a
    healthy eye):
      * Works only inside the retina (FOV mask, eroded away from the rim),
        and excludes the optic disc and its immediate surround.
      * Compares each pixel with its *local background* (large median
        filter) and measures contrast in robust standard deviations of the
        image, so exposure and camera differences cancel out.
      * Keeps only blob-shaped candidates (multi-scale Hessian: both
        curvatures strong), which rejects vessels, and an annulus test that
        rejects vessel crossings and bifurcations.
      * Rejects elongated or non-solid shapes, and bright spots whose colour
        is neither exudate-yellow nor cotton-wool white (reflexes).
      * Size limits scale with the FOV diameter, so they hold at any
        resolution.

    Counts from this detector are screening estimates. A trained lesion
    model (e.g. on IDRiD / DDR) should replace it before clinical use.
    """

    REF_FOV_DIAMETER = 560.0   # px; size limits below are defined at this scale
    N_ORIENTATIONS = 12

    # Thresholds in robust SDs of the background-subtracted green channel
    RED_PEAK_K = 7.0           # lesion centre this much darker than background (~20 grey levels)
    RED_BLOB_MIN = 1.5         # minimum Hessian blob response
    BRIGHT_PEAK_K = 12.0       # exudates are high-contrast; lower values pick up nerve-fibre sheen
    BRIGHT_BLOB_MIN = 2.0
    MIN_ISOTROPY = 0.35        # eigenvalue ratio: 1 = perfectly round, 0 = line
    MAX_RING_FRACTION = 0.12   # share of the surrounding ring that is also dark/bright

    # Areas (px) at the reference FOV diameter
    MIN_LESION_AREA = 6
    MA_MAX_AREA = 40
    HE_MAX_AREA = 900
    EX_MAX_AREA = 1500
    CWS_MIN_AREA = 120
    CWS_MAX_AREA = 3000
    CWS_WHITENESS = 0.8        # dB/dG of the spot vs local background: CWS are white
    EX_MAX_WHITENESS = 0.7     # hard exudates are yellow (blue rises much less than green).
                               # Spots in between are usually nerve-fibre / vessel-wall reflexes.
    CWS_MAX_PEAK_K = 25.0      # CWS are soft; very high-contrast spots are exudates
    MAX_ELONGATION = 3.0
    MIN_SOLIDITY = 0.8         # area / convex-hull area; vessel crossings are '+' or 'Y' shaped

    def __init__(self):
        self.pre = RetinalPreprocessor()

    # ------------------------------------------------------------------ API
    def detect_lesions(self, image_bgr: np.ndarray,
                       vessel_mask: np.ndarray = None,
                       disc_mask: np.ndarray = None,
                       disc_center: Optional[Tuple[int, int]] = None,
                       fovea_center: Optional[Tuple[int, int]] = None,
                       disc_diameter: Optional[float] = None) -> Dict[str, Any]:
        """
        Args:
            image_bgr: BGR fundus image.
            vessel_mask: vessel mask in the SAME coordinates as image_bgr.
            disc_mask: optic disc mask in the same coordinates (optional).
            disc_center, fovea_center: (x, y) in image coordinates (optional).
            disc_diameter: disc diameter in px (optional; estimated if absent).
        """
        if image_bgr is None or image_bgr.size == 0:
            return self._empty_result()

        h, w = image_bgr.shape[:2]
        fov = self.pre.create_fov_mask(image_bgr)
        geo = self.pre.fov_geometry(fov)
        D = geo["diameter"]
        if fov.sum() < 0.05 * h * w:
            return self._empty_result()
        s2 = (D / self.REF_FOV_DIAMETER) ** 2  # area scale

        dd = disc_diameter or D * expected_disc_fraction()
        if disc_center is None:
            loc = self.pre.locate_optic_disc(image_bgr, fov)
            disc_center = loc["center"] if loc["brightness_ratio"] >= 1.15 else None
        if fovea_center is None and disc_center is not None:
            fovea_center = self.pre.locate_fovea(image_bgr, fov, disc_center, dd)["center"]

        # Region we analyse: retina minus a rim band (rim glare and notch).
        rim_px = max(3, int(0.03 * D))
        inner = cv2.erode(fov, cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * rim_px + 1, 2 * rim_px + 1)))

        exclude = np.zeros((h, w), dtype=bool)
        if disc_mask is not None and disc_mask.shape[:2] == (h, w) and disc_mask.any():
            k = int(0.4 * dd) | 1
            exclude |= cv2.dilate(disc_mask.astype(np.uint8),
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
        elif disc_center is not None:
            disc_circle = np.zeros((h, w), dtype=np.uint8)
            cv2.circle(disc_circle, tuple(int(v) for v in disc_center), int(0.75 * dd), 1, -1)
            exclude |= disc_circle > 0
        analysable = (inner > 0) & ~exclude

        vessels = None
        if vessel_mask is not None and vessel_mask.shape[:2] == (h, w):
            vessels = vessel_mask > 0

        green = image_bgr[:, :, 1]
        bg, diff = self._background_difference(green, fov, D)

        ma_mask, he_mask = self._detect_red_lesions(diff, analysable, vessels, D, s2)
        ex_mask, cws_mask = self._detect_bright_lesions(image_bgr, diff, analysable, D, s2)

        ma_count, ma_area = self._count_and_area(ma_mask)
        he_count, he_area = self._count_and_area(he_mask)
        ex_count, ex_area = self._count_and_area(ex_mask)
        cws_count, cws_area = self._count_and_area(cws_mask)

        total_px = max(int(fov.sum()), 1)
        quadrants = self._quadrant_counts(he_mask | ma_mask, disc_center, fovea_center, geo)
        he_quadrants = self._quadrant_counts(he_mask, disc_center, fovea_center, geo)

        ex_near_fovea = 0
        if fovea_center is not None and ex_count:
            n, _, _, cents = cv2.connectedComponentsWithStats(ex_mask.astype(np.uint8))
            fx, fy = fovea_center
            ex_near_fovea = int(sum(
                1 for i in range(1, n)
                if (cents[i][0] - fx) ** 2 + (cents[i][1] - fy) ** 2 <= dd ** 2))

        overlay_base64 = self._overlay(image_bgr, ma_mask, he_mask, ex_mask, cws_mask)
        lesion_risk = self._summarise(ma_count, he_count, ex_count, cws_count)

        return {
            "microaneurysms_count": ma_count,
            "microaneurysms_area_pct": round(ma_area / total_px * 100, 4),
            "hemorrhages_count": he_count,
            "hemorrhages_area_pct": round(he_area / total_px * 100, 4),
            "hard_exudates_count": ex_count,
            "hard_exudates_area_pct": round(ex_area / total_px * 100, 4),
            "cotton_wool_spots_count": cws_count,
            "cotton_wool_spots_area_pct": round(cws_area / total_px * 100, 4),
            "total_lesion_count": ma_count + he_count + ex_count + cws_count,
            "red_lesions_per_quadrant": quadrants,
            "hemorrhages_per_quadrant": he_quadrants,
            "quadrants_with_hemorrhages": sum(1 for v in he_quadrants.values() if v > 0),
            "hard_exudates_within_1dd_of_fovea": ex_near_fovea,
            "fovea_located": fovea_center is not None,
            "lesion_risk_level": lesion_risk["level"],
            "lesion_summary": lesion_risk["summary"],
            "method": "classical (background-normalised contrast + oriented line openings)",
            "overlay_image_base64": f"data:image/png;base64,{overlay_base64}",
        }

    # ------------------------------------------------------------ internals
    def _background_difference(self, green: np.ndarray, fov: np.ndarray,
                               D: float) -> Tuple[np.ndarray, np.ndarray]:
        """green - local background, normalised to robust SD units inside the FOV."""
        g = green.astype(np.uint8).copy()
        med = int(np.median(g[fov > 0])) if fov.any() else 0
        g[fov == 0] = med  # stop the black surround bleeding into the background
        k = max(5, int(D / 18) | 1)
        bg = cv2.medianBlur(g, k).astype(np.float32)
        diff = g.astype(np.float32) - bg
        vals = diff[fov > 0]
        mad = float(np.median(np.abs(vals - np.median(vals)))) + 1e-6
        return bg, diff / (1.4826 * mad)

    def _blobness(self, img: np.ndarray, D: float) -> np.ndarray:
        """
        Multi-scale Hessian blob response for bright blobs in `img`.
        Round lesions curve the same way in every direction (both Hessian
        eigenvalues strongly negative); vessels curve in one direction only
        (one eigenvalue ~0). Response = scale-normalised smaller-magnitude
        eigenvalue, kept only where the two eigenvalues are similar.
        """
        f = D / self.REF_FOV_DIAMETER
        best = np.zeros(img.shape, np.float32)
        for sigma in (1.2 * f, 2.0 * f, 3.2 * f, 5.0 * f):
            g = cv2.GaussianBlur(img, (0, 0), max(sigma, 0.8))
            hxx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3)
            hyy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3)
            hxy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3)
            tr = hxx + hyy
            det_term = np.sqrt(np.maximum((hxx - hyy) ** 2 + 4 * hxy ** 2, 0))
            l1 = (tr - det_term) / 2  # more negative
            l2 = (tr + det_term) / 2  # less negative
            iso = np.where(l1 < 0, l2 / np.minimum(l1, -1e-6), 0)  # in [0,1] when both < 0
            resp = np.where((l2 < 0) & (iso > self.MIN_ISOTROPY), -l2 * sigma ** 2, 0)
            best = np.maximum(best, resp.astype(np.float32))
        return best

    def _blob_regions(self, contrast: np.ndarray, analysable: np.ndarray, D: float,
                      min_peak: float, min_blob: float):
        """
        Find blob-shaped peaks in a contrast map (SD units, lesion = positive)
        and grow each into a region (pixels above half the peak contrast).
        Yields (mask, area, peak_contrast). Rejects junctions/vessel pieces
        using an annulus test: around a real lesion the ring is background;
        around a vessel crossing, dark arms run through the ring.
        """
        f = D / self.REF_FOV_DIAMETER
        blob = self._blobness(contrast, D)
        k = max(3, int(4 * f) | 1)
        peaks = (blob == cv2.dilate(blob, np.ones((k, k), np.uint8))) & \
                (blob > min_blob) & (contrast > min_peak) & analysable
        ys, xs = np.nonzero(peaks)
        order = np.argsort(-contrast[ys, xs])
        taken = np.zeros(contrast.shape, bool)
        h, w = contrast.shape
        rmax = int(max(10, 22 * f))
        for idx in order:
            y, x = int(ys[idx]), int(xs[idx])
            if taken[y, x]:
                continue
            pk = float(contrast[y, x])
            y0, y1 = max(0, y - rmax), min(h, y + rmax + 1)
            x0, x1 = max(0, x - rmax), min(w, x + rmax + 1)
            win = (contrast[y0:y1, x0:x1] > max(0.5 * pk, min_peak * 0.6)).astype(np.uint8)
            n, lab = cv2.connectedComponents(win, connectivity=8)
            lid = lab[y - y0, x - x0]
            if lid == 0:
                continue
            reg = lab == lid
            touches_edge = reg[0, :].any() or reg[-1, :].any() or reg[:, 0].any() or reg[:, -1].any()
            if touches_edge:  # grew into something bigger than a lesion (vessel/fovea)
                continue
            area = int(reg.sum())
            # Annulus test
            r_eq = np.sqrt(area / np.pi)
            reg_u8 = reg.astype(np.uint8)
            outer = cv2.dilate(reg_u8, cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (int(4 * r_eq + 6 * f) | 1,) * 2))
            inner_r = cv2.dilate(reg_u8, cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (int(2 * r_eq + 3 * f) | 1,) * 2))
            ring = (outer > 0) & (inner_r == 0)
            if ring.any():
                ring_frac = float((contrast[y0:y1, x0:x1][ring] > 0.4 * pk).mean())
                if ring_frac > self.MAX_RING_FRACTION:
                    continue
            full = np.zeros(contrast.shape, bool)
            full[y0:y1, x0:x1] = reg
            if (full & taken).any():
                continue
            taken |= cv2.dilate(full.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            yield full, area, pk

    def _is_compact(self, m: np.ndarray, area: int) -> bool:
        """Round-ish and solid: rejects vessel fragments, crossings and bifurcations."""
        ys, xs = np.nonzero(m)
        if area < 6:
            return True
        rect = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
        rw, rh = rect[1]
        if max(rw, rh) / max(min(rw, rh), 1) > self.MAX_ELONGATION:
            return False
        if area >= 30:
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            c = max(cnts, key=cv2.contourArea)
            hull = cv2.contourArea(cv2.convexHull(c))
            if hull > 0 and cv2.contourArea(c) / hull < self.MIN_SOLIDITY:
                return False
        return True

    def _detect_red_lesions(self, diff, analysable, vessels, D, s2):
        dark = np.clip(-diff, 0, None).astype(np.float32)  # darker than background, SD units
        ma = np.zeros(dark.shape, bool)
        he = np.zeros(dark.shape, bool)
        for m, area, pk in self._blob_regions(dark, analysable, D, self.RED_PEAK_K, self.RED_BLOB_MIN):
            if area < self.MIN_LESION_AREA * s2 or area > self.HE_MAX_AREA * s2:
                continue
            if not self._is_compact(m, area):
                continue
            if area <= self.MA_MAX_AREA * s2:
                ma |= m
            else:
                he |= m
        return ma, he

    def _detect_bright_lesions(self, image_bgr, diff, analysable, D, s2):
        bright = np.clip(diff, 0, None).astype(np.float32)
        img = image_bgr.astype(np.float32)
        k = max(5, int(D / 18) | 1)
        local = [cv2.medianBlur(image_bgr[:, :, c], k).astype(np.float32) for c in range(3)]
        ex = np.zeros(bright.shape, bool)
        cws = np.zeros(bright.shape, bool)
        for m, area, pk in self._blob_regions(bright, analysable, D, self.BRIGHT_PEAK_K, self.BRIGHT_BLOB_MIN):
            if area < self.MIN_LESION_AREA * s2 or area > self.CWS_MAX_AREA * s2:
                continue
            if not self._is_compact(m, area):
                continue
            dB = float((img[:, :, 0][m] - local[0][m]).mean())
            dG = float((img[:, :, 1][m] - local[1][m]).mean())
            dR = float((img[:, :, 2][m] - local[2][m]).mean())
            if dG <= 0:
                continue
            whiteness = dB / dG  # yellow exudates lift blue less than green; white CWS lift both
            if whiteness >= self.CWS_WHITENESS and area >= self.CWS_MIN_AREA * s2 and pk < self.CWS_MAX_PEAK_K:
                cws |= m
            elif area <= self.EX_MAX_AREA * s2 and whiteness < self.EX_MAX_WHITENESS and dR >= 0:
                ex |= m
        return ex, cws

    def _quadrant_counts(self, mask, disc_center, fovea_center, geo) -> Dict[str, int]:
        """Lesion count per retinal quadrant, split through the fovea (or FOV centre)."""
        quads = {"superotemporal": 0, "superonasal": 0, "inferotemporal": 0, "inferonasal": 0}
        if not mask.any():
            return quads
        cx, cy = fovea_center if fovea_center is not None else (geo["cx"], geo["cy"])
        if disc_center is not None and fovea_center is not None:
            temporal_is_right = fovea_center[0] > disc_center[0]
        elif disc_center is not None:
            temporal_is_right = disc_center[0] < geo["cx"]
        else:
            temporal_is_right = True
        n, _, _, cents = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        for i in range(1, n):
            x, y = cents[i]
            sup = "supero" if y < cy else "infero"
            temporal = (x > cx) == temporal_is_right
            quads[sup + ("temporal" if temporal else "nasal")] += 1
        return quads

    def _overlay(self, image_bgr, ma, he, ex, cws) -> str:
        overlay = image_bgr.copy()
        overlay[ma] = [255, 255, 0]    # cyan: microaneurysms
        overlay[he] = [0, 0, 255]      # red: haemorrhages
        overlay[ex] = [0, 255, 255]    # yellow: hard exudates
        overlay[cws] = [255, 0, 255]   # magenta: cotton wool spots
        blended = cv2.addWeighted(image_bgr, 0.4, overlay, 0.6, 0)
        for m, col in [(ma, (255, 255, 0)), (he, (0, 0, 255)), (ex, (0, 255, 255)), (cws, (255, 0, 255))]:
            if m.any():
                cnts, _ = cv2.findContours(cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)),
                                           cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(blended, cnts, -1, col, 1)
        _, buffer = cv2.imencode(".png", blended)
        return base64.b64encode(buffer).decode("utf-8")

    def _count_and_area(self, mask: np.ndarray) -> Tuple[int, int]:
        if mask is None or not np.any(mask):
            return 0, 0
        num_labels, _ = cv2.connectedComponents(mask.astype(np.uint8))
        return max(0, num_labels - 1), int(np.sum(mask))

    def _summarise(self, ma: int, he: int, ex: int, cws: int) -> Dict[str, str]:
        """Plain description of what was found. Grading is done by DiabeticRetinopathyGrader."""
        if ma == he == ex == cws == 0:
            return {"level": "No Lesions Detected",
                    "summary": "No microaneurysms, haemorrhages or exudates detected."}
        if he == ex == cws == 0:
            return {"level": "Microaneurysms Only",
                    "summary": f"{ma} microaneurysm(s) detected; no other lesions."}
        parts = [f"{n} {name}" for n, name in [(ma, "microaneurysm(s)"), (he, "haemorrhage(s)"),
                                                (ex, "hard exudate(s)"), (cws, "cotton wool spot(s)")] if n]
        return {"level": "Lesions Detected", "summary": "Detected: " + ", ".join(parts) + "."}

    def _empty_result(self) -> Dict[str, Any]:
        quads = {"superotemporal": 0, "superonasal": 0, "inferotemporal": 0, "inferonasal": 0}
        return {
            "microaneurysms_count": 0, "microaneurysms_area_pct": 0.0,
            "hemorrhages_count": 0, "hemorrhages_area_pct": 0.0,
            "hard_exudates_count": 0, "hard_exudates_area_pct": 0.0,
            "cotton_wool_spots_count": 0, "cotton_wool_spots_area_pct": 0.0,
            "total_lesion_count": 0,
            "red_lesions_per_quadrant": dict(quads), "hemorrhages_per_quadrant": dict(quads),
            "quadrants_with_hemorrhages": 0, "hard_exudates_within_1dd_of_fovea": 0,
            "fovea_located": False,
            "lesion_risk_level": "Not analysable", "lesion_summary": "Image could not be analysed.",
            "method": "classical", "overlay_image_base64": "",
        }
