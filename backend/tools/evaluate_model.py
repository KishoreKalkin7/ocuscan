"""
Measure the OcuScan network's discrimination and calibration on a labelled set.

The AUCs in model/model_config.json came with the weights, without the data
or code that produced them. Run this on a held-out labelled dataset to check
them before relying on the model.

Input CSV (one row per patient), image paths relative to the CSV's folder:

    left_image,right_image,age,sex,heart_label,kidney_label
    imgs/p001_L.jpg,imgs/p001_R.jpg,63,male,1,0
    imgs/p002_L.jpg,imgs/p002_R.jpg,48,female,0,

Labels are 0/1; leave a label blank if unknown for that patient. Define the
outcome before running (for example: CVD event within N years; CKD stage 3+
as eGFR < 60), and report it with the results.

Usage (from backend/):
    python tools/evaluate_model.py path/to/labels.csv --out predictions.csv
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.predictor import OcuScanPredictor  # noqa: E402


def bootstrap_auc(y, p, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    aucs = []
    idx = np.arange(len(y))
    for _ in range(n_boot):
        s = rng.choice(idx, size=len(idx), replace=True)
        if len(np.unique(y[s])) < 2:
            continue
        aucs.append(roc_auc_score(y[s], p[s]))
    return (float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))) if aucs else (None, None)


def calibration_table(y, p, bins=10):
    order = np.argsort(p)
    rows = []
    for chunk in np.array_split(order, min(bins, len(order))):
        if len(chunk):
            rows.append({"n": int(len(chunk)), "mean_predicted": round(float(p[chunk].mean()), 4),
                         "observed_rate": round(float(y[chunk].mean()), 4)})
    return rows


def summarise(name, y, p):
    if len(y) == 0:
        return {"task": name, "n": 0, "note": "no labels"}
    out = {"task": name, "n": int(len(y)), "positives": int(y.sum()),
           "prevalence": round(float(y.mean()), 4), "brier": round(float(brier_score_loss(y, p)), 4),
           "calibration_by_decile": calibration_table(y, p)}
    if len(np.unique(y)) == 2:
        lo, hi = bootstrap_auc(y, p)
        out["auc"] = round(float(roc_auc_score(y, p)), 4)
        out["auc_95ci"] = [None if lo is None else round(lo, 4), None if hi is None else round(hi, 4)]
    else:
        out["auc"] = None
        out["note"] = "AUC needs both positive and negative cases"
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--model", default=os.path.join(os.path.dirname(__file__), "..", "model", "ocuscan_best.pth"))
    ap.add_argument("--out", help="write per-patient model outputs to this CSV")
    args = ap.parse_args(argv)

    predictor = OcuScanPredictor(os.path.abspath(args.model))
    base = os.path.dirname(os.path.abspath(args.csv))
    rows, preds = [], []
    with open(args.csv, newline="") as f:
        for row in csv.DictReader(f):
            with open(os.path.join(base, row["left_image"]), "rb") as fl, \
                 open(os.path.join(base, row["right_image"]), "rb") as fr:
                r = predictor.predict(fl.read(), fr.read(), int(float(row["age"])), row["sex"], explain=False)
            preds.append((r["heart_risk"]["model_output"]["value"], r["kidney_risk"]["model_output"]["value"]))
            rows.append(row)

    report = {"model": predictor.config.get("model_name"), "input_size_px": predictor.img_size,
              "reported_in_config": {k: v for k, v in predictor.config.items() if k.endswith("_auc")}}
    for i, task in enumerate(("heart", "kidney")):
        y, p = [], []
        for row, pr in zip(rows, preds):
            lab = (row.get(f"{task}_label") or "").strip()
            if lab in ("0", "1"):
                y.append(int(lab)); p.append(pr[i])
        report[task] = summarise(task, np.array(y), np.array(p))

    if args.out:
        with open(args.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["left_image", "right_image", "heart_output", "kidney_output"])
            for row, pr in zip(rows, preds):
                w.writerow([row["left_image"], row["right_image"], pr[0], pr[1]])

    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
