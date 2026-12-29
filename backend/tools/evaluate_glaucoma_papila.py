"""
How well does OcuScan's glaucoma screen separate glaucoma from healthy eyes?

Uses PAPILA's clinical diagnosis per eye (0 healthy, 1 glaucoma, 2 suspect)
on the same held-out patients as tools/train_disc_cup.py (every 5th patient),
and runs each photo through the app's optic disc segmentor + glaucoma
assessor at the app's working resolution.

Reports, for the classical method and (if given) a trained model:
  * AUC of the measured vertical cup-to-disc ratio, glaucoma vs healthy
  * sensitivity / specificity of the app's "refer" decision (urgency >= 2)
  * the same AUC using expert 1's hand-drawn VCDR, as a ceiling: a photo-only
    VCDR screen cannot do better than the experts' own outlines.

Usage (from backend/):
    python tools/evaluate_glaucoma_papila.py --papila /path/to/PAPILA [--model model/disc_cup_unet.pth]
"""
import argparse
import glob
import json
import os
import re
import sys

import cv2
import numpy as np

BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BACKEND)


def diagnoses(root):
    import pandas as pd
    out = {}
    for eye, f in (("OD", "patient_data_od"), ("OS", "patient_data_os")):
        path = glob.glob(os.path.join(root, "**", f + ".xlsx"), recursive=True)[0]
        df = pd.read_excel(path, header=None)
        for _, row in df.iloc[3:].iterrows():
            pid = str(row[0]).strip().lstrip("#")
            if pid.isdigit() and not pd.isna(row[3]):
                out[(pid.zfill(3), eye)] = int(row[3])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--papila", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--fov-deg", type=float, default=30.0)
    ap.add_argument("--out", default=None, help="write the JSON report here")
    args = ap.parse_args(argv)
    os.environ["OCUSCAN_CAMERA_FOV_DEG"] = str(args.fov_deg)

    from sklearn.metrics import roc_auc_score
    from segmentation import OpticDiscSegmentor
    from diagnosis.glaucoma_assessor import GlaucomaAssessor
    from tools.train_disc_cup import find_papila, read_contour, contour_mask, vcdr

    items = find_papila(args.papila)
    patients = sorted({it["patient"] for it in items})
    test_p = set(patients[::5])
    test = [it for it in items if it["patient"] in test_p]
    dx = diagnoses(args.papila)
    assessor = GlaucomaAssessor()

    def run(seg):
        rows = []
        for it in test:
            label = dx.get((it["patient"].zfill(3), it["eye"]))
            if label is None:
                continue
            img = cv2.imread(it["image"])
            gt_shape = img.shape[:2]
            gt_vcdr = vcdr(contour_mask(read_contour(it["disc1"]), gt_shape),
                           contour_mask(read_contour(it["cup1"]), gt_shape) & contour_mask(read_contour(it["disc1"]), gt_shape))
            h, w = img.shape[:2]
            s = min(1.0, 768 / max(h, w))  # the app's working resolution
            work = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
            od = seg.segment(cv2.imencode(".png", work)[1].tobytes())
            g = assessor.evaluate(od, eye="right" if it["eye"] == "OD" else "left")
            rows.append({"label": label, "vcdr": od["vcdr"], "refer": g["urgency_level"] >= 2,
                         "gt_vcdr": gt_vcdr, "measurable": od["cdr_measurable"]})
        return rows

    def summarise(rows):
        hg = [r for r in rows if r["label"] in (0, 1)]
        meas = [r for r in hg if r["vcdr"] is not None]
        y = np.array([r["label"] for r in meas])
        out = {"eyes": len(rows), "healthy": sum(r["label"] == 0 for r in rows),
               "glaucoma": sum(r["label"] == 1 for r in rows), "suspect": sum(r["label"] == 2 for r in rows),
               "measurable_rate": round(len(meas) / max(len(hg), 1), 3)}
        if len(set(y)) == 2:
            out["vcdr_auc"] = round(float(roc_auc_score(y, [r["vcdr"] for r in meas])), 3)
        pos = [r for r in hg if r["label"] == 1]
        neg = [r for r in hg if r["label"] == 0]
        out["refer_sensitivity"] = round(sum(r["refer"] for r in pos) / max(len(pos), 1), 3)
        out["refer_specificity"] = round(sum(not r["refer"] for r in neg) / max(len(neg), 1), 3)
        gt = [r for r in hg if r["gt_vcdr"] is not None]
        if len({r["label"] for r in gt}) == 2:
            out["expert_vcdr_auc_ceiling"] = round(float(roc_auc_score([r["label"] for r in gt], [r["gt_vcdr"] for r in gt])), 3)
        return out

    report = {"classical": summarise(run(OpticDiscSegmentor()))}
    if args.model:
        report["trained"] = summarise(run(OpticDiscSegmentor(args.model)))
    print(json.dumps(report, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    main()
