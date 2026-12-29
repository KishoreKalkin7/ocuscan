"""
Per-eye retinal analysis and patient-level combination.

Every step runs on BOTH eyes (the old pipeline analysed only the left eye and
sent the right eye to the neural network alone, so right-eye disease was
missed and swapping the uploads changed the result).

Nothing here substitutes a default value for a failed measurement: a value
that could not be measured is None, the reason goes into `warnings`, and
the report shows "Not measurable".
"""
import base64
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from segmentation import RetinalPreprocessor
from morphometrics import microns_per_pixel, camera_fov_degrees

WORKING_MAX_SIDE = 768      # segmentation / lesion working resolution
CALIBRE_MAX_SIDE = 2048     # vessel widths are measured on the photo at up to this size
NOT_MEASURABLE = "Not measurable"


# Stages of one eye's analysis, in order (see EyePipeline.analyse_eye).
PIPELINE_STAGES = ["preprocess", "vessels", "optic_disc", "lesions", "morphometrics", "calibre", "grading"]


def _b64_png(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    return base64.b64encode(buf).decode("utf-8")


def _resize_max(img: np.ndarray, max_side: int) -> Tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    if max(h, w) <= max_side:
        return img, 1.0
    s = max_side / max(h, w)
    return cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA), s


def _fmt(v, nd=2, unit=""):
    return NOT_MEASURABLE if v is None else f"{round(float(v), nd)}{unit}"


class EyePipeline:
    def __init__(self, vessel_segmentor, optic_disc_segmentor, lesion_detector, tortuosity_analyzer,
                 fractal_analyzer, bifurcation_analyzer, calibre_analyzer, dr_grader, glaucoma_assessor,
                 hypertensive_grader):
        self.vs, self.ods, self.ld = vessel_segmentor, optic_disc_segmentor, lesion_detector
        self.tort, self.frac, self.bif = tortuosity_analyzer, fractal_analyzer, bifurcation_analyzer
        self.calibre = calibre_analyzer
        self.dr, self.glaucoma, self.htn = dr_grader, glaucoma_assessor, hypertensive_grader
        self.pre = RetinalPreprocessor()

    # ------------------------------------------------------------- one eye
    def analyse_eye(self, image_bytes: bytes, eye: str, patient: Dict[str, Any],
                    progress: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
        """
        Full analysis of one eye. ``progress(stage)`` is called as each stage
        starts, with one of PIPELINE_STAGES, so callers can report real progress.
        """
        step = progress or (lambda _stage: None)
        step("preprocess")
        img_full = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
        if img_full is None:
            raise ValueError(f"{eye.capitalize()} eye: image could not be decoded.")
        warnings: List[str] = []

        img, _ = _resize_max(img_full, WORKING_MAX_SIDE)
        work_bytes = cv2.imencode(".png", img)[1].tobytes()

        # Scale (item 16): micrometres per pixel from the field of view
        fov = self.pre.create_fov_mask(img)
        fov_d = self.pre.fov_geometry(fov)["diameter"]
        um_px = microns_per_pixel(fov_d)

        step("vessels")
        v = self.vs.segment(work_bytes)
        step("optic_disc")
        od = self.ods.segment(work_bytes)
        if v.get("vessel_density", 0) < 0.02:
            warnings.append("Very few vessels detected: image may be blurred, dark or not centred on the retina.")
        if not od.get("disc_found"):
            warnings.append(f"Optic disc not found ({od.get('failure_reason') or 'unknown reason'}).")
        elif not od.get("cdr_measurable"):
            warnings.append(f"Cup-to-disc ratio not measurable ({od.get('failure_reason')}).")

        step("lesions")
        lesions = self.ld.detect_lesions(
            img, vessel_mask=v.get("binary_mask_full"),
            disc_mask=od.get("disc_mask_full") if od.get("disc_found") else None,
            disc_center=od.get("disc_center_full"), fovea_center=od.get("fovea_center_full"),
            disc_diameter=od.get("disc_diameter_full") if od.get("disc_found") else None)
        if lesions.get("lesion_risk_level") == "Not analysable":
            warnings.append("Lesion detection could not run on this image.")

        step("morphometrics")
        tort = self.tort.analyze(v.get("binary_mask"), v.get("skeleton"))
        frac = self.frac.analyze(v.get("binary_mask"))
        bif = self.bif.analyze(v.get("binary_mask"), v.get("skeleton"))
        for name, res in (("Vessel tortuosity", tort), ("Fractal dimension", frac), ("Branching geometry", bif)):
            if not res.get("measurable", True):
                warnings.append(f"{name} not measurable (too few vessel segments).")

        # Disc size and vessel calibres in micrometres
        disc_diam_um = None
        disc_diam_px = None
        if od.get("disc_found") and od.get("disc_mask_full") is not None:
            ys, _ = np.nonzero(od["disc_mask_full"])
            if len(ys):
                disc_diam_px = float(ys.max() - ys.min() + 1)  # vertical disc diameter
                disc_diam_um = disc_diam_px * um_px if um_px else None
        step("calibre")
        calibre = self._calibre(img_full, img, v, od, disc_diam_px, um_px)
        if not calibre.get("measurable"):
            warnings.append(f"Artery/vein ratio not measurable ({calibre.get('note')}).")

        # Laterality check: on a standard (non-inverted) fundus photo the
        # optic disc of a right eye is on the image's right, of a left eye on the left.
        laterality = self._laterality(od, img.shape[1])
        if laterality and laterality != eye:
            warnings.append(f"This photo looks like a {laterality} eye (optic disc on the {laterality} side) "
                            f"but was uploaded as the {eye} eye. Check the two eyes were not swapped.")

        step("grading")
        morph = {
            "tortuosity_score": tort.get("tortuosity_score"),
            "mean_arc_to_chord_ratio": tort.get("mean_arc_to_chord_ratio"),
            "fractal_dimension": frac.get("fractal_dimension"),
            "vessel_density": v.get("vessel_density"),
            "mean_murray_law_ratio": bif.get("mean_murray_law_ratio"),
            "branching_angle_status": bif.get("branching_angle_status"),
        }
        dr = self.dr.grade(lesions, morph, diabetes=patient.get("diabetes"),
                           diabetes_type=patient.get("diabetes_type"), eye=eye)
        dr["eye"] = eye
        gl = self.glaucoma.evaluate(od, eye=eye)
        htn = self.htn.grade(tort, bif, lesions, od, calibre_data=calibre,
                             systolic=patient.get("systolic"), diastolic=patient.get("diastolic"),
                             diabetes=patient.get("diabetes"))
        htn["eye"] = eye

        mm2 = (um_px / 1000.0) ** 2 if um_px else None
        measurements = {
            "um_per_px": None if um_px is None else round(um_px, 2),
            "vertical_disc_diameter_mm": None if disc_diam_um is None else round(disc_diam_um / 1000, 2),
            "cdr": od.get("cdr"), "vcdr": od.get("vcdr"),
            "rim_thickness": od.get("rim_thickness"), "isnt_compliant": od.get("isnt_compliant"),
            "avr": calibre.get("avr"), "crae_um": calibre.get("crae") if calibre.get("unit") == "um" else None,
            "crve_um": calibre.get("crve") if calibre.get("unit") == "um" else None,
            "avr_quality": calibre.get("quality"),
            "fractal_dimension": frac.get("fractal_dimension"),
            "mean_tortuosity": tort.get("mean_arc_to_chord_ratio"),
            "vessel_density_pct": None if v.get("vessel_density") is None else round(v["vessel_density"] * 100, 1),
            "lesion_area_mm2": None if mm2 is None else round(
                sum(lesions.get(f"{k}_area_pct", 0) for k in
                    ("microaneurysms", "hemorrhages", "hard_exudates", "cotton_wool_spots"))
                / 100 * float(fov.sum()) * mm2, 3),
        }

        layers = {
            "raw_fundus": f"data:image/png;base64,{_b64_png(img)}",
            "vessel_overlay": f"data:image/png;base64,{v.get('overlay_b64')}",
            "optic_disc_overlay": f"data:image/png;base64,{od.get('overlay_b64')}",
            "lesion_overlay": lesions.get("overlay_image_base64") or None,
            "av_overlay": (f"data:image/png;base64,{calibre['overlay_b64']}" if calibre.get("overlay_b64") else None),
        }
        calibre_public = {k: val for k, val in calibre.items() if k != "overlay_b64"}
        return {
            "eye": eye,
            "detected_laterality": laterality,
            "diabetic_retinopathy": dr,
            "glaucoma": gl,
            "hypertensive_retinopathy": htn,
            "lesions": {k: val for k, val in lesions.items() if k != "overlay_image_base64"},
            "vessel_calibre": calibre_public,
            "morphometrics": {"tortuosity": tort, "fractal": {k: val for k, val in frac.items()
                                                               if k not in ("box_sizes_evaluated", "box_counts")},
                              "bifurcation": {k: val for k, val in bif.items() if k != "sample_bifurcation_details"},
                              "vessel_method": v.get("stats", {}).get("method")},
            "optic_disc": {k: od.get(k) for k in ("disc_found", "cdr_measurable", "failure_reason", "method")},
            "measurements": measurements,
            "warnings": warnings,
            "_layers": layers,
        }

    def _calibre(self, img_full, img, v, od, disc_diam_px, um_px) -> Dict[str, Any]:
        """Measure widths on the photo at up to CALIBRE_MAX_SIDE px (not the 768-px working copy)."""
        if not od.get("disc_found") or v.get("binary_mask_full") is None:
            return self.calibre.analyze(None, None, None, None, None)
        big, _ = _resize_max(img_full, CALIBRE_MAX_SIDE)
        s = big.shape[1] / img.shape[1]
        if s < 1.0:
            big, s = img, 1.0
        mask = cv2.resize(v["binary_mask_full"].astype(np.uint8), (big.shape[1], big.shape[0]),
                          interpolation=cv2.INTER_NEAREST)
        cx, cy = od["disc_center_full"]
        dd = (disc_diam_px or od.get("disc_diameter_full")) * s
        return self.calibre.analyze(big, mask, (int(cx * s), int(cy * s)), dd, um_px / s if um_px else None)

    @staticmethod
    def _laterality(od: Dict[str, Any], width: int) -> Optional[str]:
        disc, fovea = od.get("disc_center_full"), od.get("fovea_center_full")
        if not od.get("disc_found") or disc is None:
            return None
        if fovea is not None:
            return "left" if disc[0] < fovea[0] else "right"
        if abs(disc[0] - width / 2) < 0.15 * width:  # disc near the centre: disc-centred photo, can't tell
            return None
        return "left" if disc[0] < width / 2 else "right"

    # ------------------------------------------------------------ patient
    def combine(self, left: Dict[str, Any], right: Dict[str, Any], patient: Dict[str, Any]) -> Dict[str, Any]:
        dr = self.dr.combine_eyes(left["diabetic_retinopathy"], right["diabetic_retinopathy"],
                                  patient.get("diabetes"), patient.get("diabetes_type"))
        gl = self.glaucoma.combine_eyes(left["glaucoma"], right["glaucoma"])
        htn = self._combine_htn(left["hypertensive_retinopathy"], right["hypertensive_retinopathy"])

        keys = ("microaneurysms_count", "hemorrhages_count", "hard_exudates_count", "cotton_wool_spots_count")
        lesion_total = {k: left["lesions"].get(k, 0) + right["lesions"].get(k, 0) for k in keys}
        lesion_total["total_lesion_count"] = sum(lesion_total.values())
        lesion_total["per_eye"] = {"left": left["lesions"], "right": right["lesions"]}

        warnings = [f"Left eye: {w}" for w in left["warnings"]] + [f"Right eye: {w}" for w in right["warnings"]]
        if left.get("detected_laterality") and left["detected_laterality"] == right.get("detected_laterality"):
            warnings.append(f"Both photos look like {left['detected_laterality']} eyes: one eye may have been uploaded twice.")
        return {"diabetic_retinopathy": dr, "glaucoma": gl, "hypertensive_retinopathy": htn,
                "lesion_breakdown": lesion_total,
                "biomarkers": self._biomarkers(left["measurements"], right["measurements"],
                                               left["lesions"], right["lesions"]),
                "warnings": warnings}

    @staticmethod
    def _combine_htn(left, right):
        worse = "left" if left.get("urgency_level", 0) >= right.get("urgency_level", 0) else "right"
        out = dict(left if worse == "left" else right)
        out["worse_eye"] = worse
        out["per_eye"] = {"left": left, "right": right}
        return out

    @staticmethod
    def _biomarkers(L, R, lesL, lesR) -> List[Dict[str, Any]]:
        def both(key, nd=2, unit=""):
            return f"OS {_fmt(L.get(key), nd, unit)} | OD {_fmt(R.get(key), nd, unit)}"

        def worst(key, judge):
            vals = [x for x in (L.get(key), R.get(key)) if x is not None]
            if not vals:
                return NOT_MEASURABLE
            statuses = [judge(x) for x in vals]
            order = ["Normal", "Borderline", "Elevated", "Suspicious", "Narrowed", "Sparse", "Elevated Curvature"]
            return max(statuses, key=lambda s: order.index(s) if s in order else 0)

        rows = [
            ("Cup-to-Disc Ratio (CDR)", "Glaucoma", "cdr", 2, "", "< 0.50",
             lambda x: "Elevated" if x >= 0.5 else "Normal", "Optic cup area relative to the disc"),
            ("Vertical CDR (VCDR)", "Glaucoma", "vcdr", 2, "", "< 0.60",
             lambda x: "Suspicious" if x >= 0.7 else ("Borderline" if x >= 0.6 else "Normal"),
             "Vertical cupping; a difference of 0.2+ between eyes is also a warning sign"),
            ("Vertical Disc Diameter", "Glaucoma", "vertical_disc_diameter_mm", 2, " mm", "about 1.5 - 2.2 mm",
             lambda x: "Normal" if 1.3 <= x <= 2.4 else "Borderline",
             "Approximate (camera field-of-view scale); large discs have larger normal cups"),
            ("Arteriole-to-Venule Ratio (AVR)", "Hypertension", "avr", 2, "", "about 0.67 - 0.75 (revised Knudtson)",
             lambda x: "Narrowed" if x < 0.6 else ("Borderline" if x < 0.67 else "Normal"),
             "Estimated from automatically labelled arteries/veins in zone B; not validated"),
            ("Central Retinal Artery Equivalent (CRAE)", "Hypertension", "crae_um", 0, " µm", "population-dependent",
             lambda x: "Normal", "Summary arteriolar calibre (approximate scale)"),
            ("Central Retinal Vein Equivalent (CRVE)", "Hypertension", "crve_um", 0, " µm", "population-dependent",
             lambda x: "Normal", "Summary venular calibre (approximate scale)"),
            ("Vascular Fractal Dimension (Df)", "Microvascular complexity", "fractal_dimension", 3, "",
             "not established for this method",
             lambda x: "Not interpreted",
             "Box-counting complexity of this app's vessel map. Published ranges (about 1.40-1.50) used other "
             "vessel-tracing methods and resolutions, so they do not apply; compare only between scans from this app"),
            ("Mean Vessel Tortuosity", "Microvascular", "mean_tortuosity", 3, "", "< 1.12",
             lambda x: "Elevated Curvature" if x >= 1.12 else "Normal", "Arc-to-chord ratio of vessel segments"),
        ]
        out = []
        for name, cat, key, nd, unit, ref, judge, sig in rows:
            out.append({"parameter": name, "category": cat, "value": both(key, nd, unit),
                        "value_left": L.get(key), "value_right": R.get(key),
                        "reference_range": ref, "status": worst(key, judge), "significance": sig})
        nl, nr = lesL.get("total_lesion_count", 0), lesR.get("total_lesion_count", 0)
        out.append({"parameter": "Total Retinal Lesions", "category": "Retinal pathology",
                    "value": f"OS {nl} | OD {nr}", "value_left": nl, "value_right": nr,
                    "reference_range": "0 lesions", "status": "Pathological" if nl + nr else "Clear",
                    "significance": (f"OS area {_fmt(L.get('lesion_area_mm2'), 3, ' mm²')} | "
                                     f"OD area {_fmt(R.get('lesion_area_mm2'), 3, ' mm²')}")})
        return out
