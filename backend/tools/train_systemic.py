"""
Train and validate retinal heart and kidney models on data with real outcomes.

The question this answers is the one that matters for OcuScan: do the
retinal photos add anything to what the patient's age, sex and recorded
risk factors already tell you? Every target is fitted twice under the same
patient-level cross-validation:

  clinical  - the form variables only
  combined  - the form variables plus retinal features

and the report gives each model's AUC with a 95% bootstrap interval, the
paired difference (combined minus clinical), AUPRC, Brier score and
calibration slope.

Whether the retina adds anything is decided by a permutation test, not by
the bootstrap interval alone: the retinal features are shuffled between
patients (keeping each patient's clinical data with their outcome) and the
whole cross-validation is rerun. The bootstrap interval of the gain ignores
the variance of refitting and was too narrow in testing: on pure-noise
targets with 60 patients it called a chance gain significant, while the
permutation test did not.

Retinal features (both eyes averaged per patient):
  embed     - the frozen OcuScan EfficientNet-B4 encoder, reduced by PCA
              inside each training fold (no leakage)
  measures  - OcuScan's own measurements: artery/vein ratio, vessel density,
              cup/disc ratio, tortuosity, fractal dimension, lesion counts.
              Slow (about 3 s per photo on a CPU); add --measures to use them.

Datasets
  --cimt DIR       China-Fundus-CIMT (figshare 10.6084/m9.figshare.27907056,
                   CC0): data_info.json plus the photo folder. Target:
                   cimt_thick (carotid intima-media thickness 0.9 mm or
                   more, a marker of atherosclerosis). Clinical: age, sex.
                   Its official test split (group 3) is also scored with
                   models trained on the other patients.
  --mbrset DIR     mBRSET (PhysioNet, credentialed): labels_mbrset.csv plus
                   the images folder. Targets: acute_myocardial_infarction,
                   nephropathy, vascular_disease, systemic_hypertension.
  --manifest CSV   anything else (for example a UK Biobank extract): one row
                   per photo with patient_id, image (path relative to the
                   CSV), eye, age, sex (male/female or 1/0), any clinical
                   columns, and 0/1 target columns. Name them with
                   --clinical and --targets.

Usage (from backend/):
    python -m tools.train_systemic --mbrset /data/mbrset --out runs/mbrset
    python -m tools.train_systemic --manifest ukb.csv --targets incident_cvd,ckd \\
        --clinical age,sex,sbp,smoking,diabetes,bmi --out runs/ukb

Outputs in --out: report.json, report.md, out-of-fold predictions per
target, and (with --save) the final models fitted on all data, which the
app can load later.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence

import warnings

import numpy as np

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MBRSET_TARGETS = ["acute_myocardial_infarction", "nephropathy", "vascular_disease", "systemic_hypertension"]
# mBRSET variables that the OcuScan form also collects, so a trained model can
# be used in the app. (mBRSET patients all have diabetes.) The target itself
# is always dropped from the inputs.
MBRSET_CLINICAL = ["age", "sex", "smoking", "obesity", "systemic_hypertension", "alcohol_consumption"]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def _num(v) -> Optional[float]:
    if v is None:
        return None
    s = str(v).strip().lower()
    if s in ("", "na", "nan", "none", "unknown"):
        return None
    if s in ("male", "m", "yes", "true"):
        return 1.0
    if s in ("female", "f", "no", "false"):
        return 0.0
    try:
        return float(s)
    except ValueError:
        return None


def _find_image(root: str, name: str) -> Optional[str]:
    for cand in (name, f"{name}.jpg", f"{name}.png", f"{name}.jpeg"):
        for sub in ("", "images", "imgs"):
            p = os.path.join(root, sub, cand)
            if os.path.isfile(p):
                return p
    return None


def load_mbrset(root: str) -> List[Dict]:
    labels = os.path.join(root, "labels_mbrset.csv")
    if not os.path.isfile(labels):
        raise SystemExit(f"labels_mbrset.csv not found in {root}")
    rows = []
    with open(labels, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            path = _find_image(root, str(r.get("file", "")).strip())
            if not path:
                continue
            if str(r.get("final_quality", "")).strip().lower() in ("no", "0", "inadequate"):
                continue  # specialists marked the photo ungradable
            rows.append({"patient_id": str(r["patient"]), "image": path,
                         "eye": "right" if str(r.get("laterality", "")).strip().lower() in ("1", "od", "right") else "left",
                         **{k: _num(r.get(k)) for k in set(MBRSET_TARGETS + MBRSET_CLINICAL)}})
    if not rows:
        raise SystemExit("no readable images found; check the folder layout")
    return rows


def load_cimt(root: str) -> List[Dict]:
    info = os.path.join(root, "data_info.json")
    if not os.path.isfile(info):
        raise SystemExit(f"data_info.json not found in {root}")
    with open(info) as f:
        meta = json.load(f)
    index: Dict[str, str] = {}
    for dirpath, _, files in os.walk(root):
        for name in files:
            if name.lower().endswith((".png", ".jpg", ".jpeg")):
                index[os.path.splitext(name)[0]] = os.path.join(dirpath, name)
    rows = []
    for pid, m in meta.items():
        for eye, key in (("right", "right_eye"), ("left", "left_eye")):
            path = index.get(os.path.splitext(str(m.get(key, "")))[0])
            if not path:
                continue
            rows.append({"patient_id": str(pid), "image": path, "eye": eye,
                         "age": _num(m.get("True_age")), "sex": _num(m.get("gender")),
                         "cimt_mm": _num(m.get("thickness")), "cimt_thick": _num(m.get("label")),
                         "split": {1: "train", 2: "validation", 3: "test"}.get(m.get("group"), "train")})
    if not rows:
        raise SystemExit("no photos found next to data_info.json; unzip the photo archive there")
    return rows


def load_manifest(path: str, columns: Sequence[str]) -> List[Dict]:
    base = os.path.dirname(os.path.abspath(path))
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            img = os.path.join(base, r["image"])
            if not os.path.isfile(img):
                continue
            rows.append({"patient_id": str(r["patient_id"]), "image": img, "eye": r.get("eye", ""),
                         **{c: _num(r.get(c)) for c in columns}})
    return rows


# ---------------------------------------------------------------------------
# Retinal features
# ---------------------------------------------------------------------------
def embed_images(paths: List[str], cache: str, batch: int = 16) -> np.ndarray:
    """1792-d features from the frozen OcuScan encoder, cached by path."""
    import torch
    from utils.predictor import OcuScanPredictor

    store: Dict[str, np.ndarray] = {}
    if os.path.isfile(cache):
        d = np.load(cache, allow_pickle=True)
        store = dict(zip(d["paths"].tolist(), d["feats"]))
    todo = [p for p in paths if p not in store]
    if todo:
        model_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model")
        pred = OcuScanPredictor(os.path.join(model_dir, "ocuscan_best.pth"),
                                os.path.join(model_dir, "model_config.json"))
        t0 = time.time()
        for i in range(0, len(todo), batch):
            chunk = todo[i:i + batch]
            x = torch.stack([pred.preprocess(open(p, "rb").read())[0] for p in chunk])
            with torch.no_grad():
                f = pred.model.encoder(x).cpu().numpy()
            store.update(zip(chunk, f))
            done = min(i + batch, len(todo))
            if done % (batch * 10) == 0 or done == len(todo):
                print(f"  embedded {done}/{len(todo)} photos ({time.time() - t0:.0f}s)", flush=True)
        np.savez(cache, paths=np.array(list(store.keys()), dtype=object), feats=np.stack(list(store.values())))
    return np.stack([store[p] for p in paths])


MEASURE_NAMES = ["avr", "vessel_density", "vcdr", "tortuosity", "fractal", "microaneurysms", "hemorrhages",
                 "hard_exudates", "cotton_wool_spots", "dr_grade"]


def measure_images(paths: List[str], cache: str) -> np.ndarray:
    """OcuScan's own retinal measurements per photo (NaN where not measurable), cached."""
    store: Dict[str, List[float]] = {}
    if os.path.isfile(cache):
        with open(cache) as f:
            store = json.load(f)
    todo = [p for p in paths if p not in store]
    if todo:
        from analysis.pipeline import EyePipeline
        import api.main as app  # loads the trained segmentation models
        pipe: EyePipeline = app.eye_pipeline
        t0 = time.time()
        for i, p in enumerate(todo, 1):
            try:
                r = pipe.analyse_eye(open(p, "rb").read(), "left", {"diabetes": True})
                m, les = r.get("measurements", {}), r.get("lesions", {})
                vals = [m.get("avr"), m.get("vessel_density_pct"), m.get("vcdr"), m.get("mean_tortuosity"),
                        m.get("fractal_dimension"), les.get("microaneurysms_count"), les.get("hemorrhages_count"),
                        les.get("hard_exudates_count"), les.get("cotton_wool_spots_count"),
                        r.get("diabetic_retinopathy", {}).get("dr_grade")]
            except Exception:
                vals = [None] * len(MEASURE_NAMES)
            store[p] = [float(v) if isinstance(v, (int, float)) else float("nan") for v in vals]
            if i % 25 == 0 or i == len(todo):
                print(f"  measured {i}/{len(todo)} photos ({time.time() - t0:.0f}s)", flush=True)
                with open(cache, "w") as f:
                    json.dump(store, f)
    return np.array([store[p] for p in paths], dtype=float)


def per_patient(rows: List[Dict], per_image: Optional[np.ndarray]):
    """Average photo features per patient; patient-level variables from the first photo."""
    order: List[str] = []
    idx: Dict[str, List[int]] = {}
    for i, r in enumerate(rows):
        if r["patient_id"] not in idx:
            order.append(r["patient_id"])
            idx[r["patient_id"]] = []
        idx[r["patient_id"]].append(i)
    first = [rows[idx[p][0]] for p in order]
    feats = None
    if per_image is not None:
        feats = np.stack([np.nanmean(per_image[idx[p]], axis=0) for p in order])
    return order, first, feats


# ---------------------------------------------------------------------------
# Modelling and metrics
# ---------------------------------------------------------------------------
def _pipeline(n_clin: int, n_embed: int, n_meas: int, n_pca: int, seed: int):
    from sklearn.compose import ColumnTransformer
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    parts = []
    if n_clin:
        parts.append(("clin", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                                        ("sc", StandardScaler())]), list(range(n_clin))))
    if n_embed:
        parts.append(("emb", Pipeline([("sc", StandardScaler()),
                                       ("pca", PCA(n_components=min(n_pca, n_embed), random_state=seed))]),
                      list(range(n_clin, n_clin + n_embed))))
    if n_meas:
        s = n_clin + n_embed
        parts.append(("meas", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                                        ("sc", StandardScaler())]), list(range(s, s + n_meas))))
    return Pipeline([("cols", ColumnTransformer(parts)),
                     # No class re-weighting: it would shift every probability towards 50%
                     # and the app reports these as probabilities for the training population.
                     ("lr", LogisticRegressionCV(Cs=np.logspace(-3, 1, 9), cv=3, scoring="roc_auc",
                                                 max_iter=2000))])


def oof_predictions(X: np.ndarray, y: np.ndarray, n_clin: int, n_embed: int, n_meas: int, folds: int,
                    repeats: int, n_pca: int, seed: int) -> np.ndarray:
    """Out-of-fold probabilities (one row per patient), averaged over repeats."""
    from sklearn.model_selection import StratifiedKFold
    preds = np.zeros((repeats, len(y)))
    for rep in range(repeats):
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed + rep)
        for tr, te in skf.split(X, y):
            m = _pipeline(n_clin, n_embed, n_meas, n_pca, seed)
            m.fit(X[tr], y[tr])
            preds[rep, te] = m.predict_proba(X[te])[:, 1]
    return preds.mean(axis=0)


def calibration_slope(y: np.ndarray, p: np.ndarray) -> Optional[float]:
    from sklearn.linear_model import LogisticRegression
    p = np.clip(p, 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p)).reshape(-1, 1)
    if len(np.unique(y)) < 2:
        return None
    return float(LogisticRegression(C=1e6, max_iter=1000).fit(lp, y).coef_[0, 0])


def compare(y: np.ndarray, p_clin: np.ndarray, p_comb: np.ndarray, n_boot: int, seed: int) -> Dict:
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
    rng = np.random.default_rng(seed)
    a_clin, a_comb, diff = [], [], []
    n = len(y)
    for _ in range(n_boot):
        s = rng.integers(0, n, n)
        if len(np.unique(y[s])) < 2:
            continue
        c1, c2 = roc_auc_score(y[s], p_clin[s]), roc_auc_score(y[s], p_comb[s])
        a_clin.append(c1)
        a_comb.append(c2)
        diff.append(c2 - c1)

    def ci(v):
        return [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]

    def block(p, boots):
        return {"auc": round(float(roc_auc_score(y, p)), 3), "auc_95ci": ci(boots),
                "auprc": round(float(average_precision_score(y, p)), 3),
                "brier": round(float(brier_score_loss(y, p)), 4),
                "calibration_slope": None if calibration_slope(y, p) is None else round(calibration_slope(y, p), 2)}

    d = float(roc_auc_score(y, p_comb) - roc_auc_score(y, p_clin))
    lo, hi = ci(diff)
    return {"clinical": block(p_clin, a_clin), "combined": block(p_comb, a_comb),
            "auc_gain": round(d, 3), "auc_gain_95ci": [lo, hi]}


# ---------------------------------------------------------------------------
def run(rows: List[Dict], targets: Sequence[str], clinical: Sequence[str], out: str, use_embed: bool,
        use_measures: bool, folds: int, repeats: int, n_pca: int, n_boot: int, seed: int,
        save: bool, min_positives: int, permutations: int = 200, dataset: str = "") -> Dict:
    os.makedirs(out, exist_ok=True)
    paths = [r["image"] for r in rows]
    emb = embed_images(paths, os.path.join(out, "embeddings.npz")) if use_embed else None
    meas = measure_images(paths, os.path.join(out, "measures.json")) if use_measures else None
    per_image = None
    if emb is not None or meas is not None:
        per_image = np.concatenate([a for a in (emb, meas) if a is not None], axis=1)
    pids, first, feats = per_patient(rows, per_image)
    n_embed = emb.shape[1] if emb is not None else 0
    n_meas = meas.shape[1] if meas is not None else 0

    report = {"dataset": dataset, "patients": len(pids), "photos": len(rows), "folds": folds, "repeats": repeats,
              "retinal_features": [n for n, on in (("embed", use_embed), ("measures", use_measures)) if on],
              "targets": {}}
    for target in targets:
        clin = [c for c in clinical if c != target]
        y_all = np.array([np.nan if r.get(target) is None else r[target] for r in first], dtype=float)
        keep = ~np.isnan(y_all)
        y = y_all[keep].astype(int)
        pos = int(y.sum())
        entry = {"n": int(keep.sum()), "positives": pos, "clinical_inputs": clin}
        if pos < min_positives or (len(y) - pos) < min_positives:
            entry["skipped"] = f"fewer than {min_positives} positives or negatives"
            report["targets"][target] = entry
            print(f"{target}: skipped ({pos} positives)")
            continue
        Xc = np.array([[np.nan if r.get(c) is None else r[c] for c in clin] for r in first], dtype=float)[keep]
        k = min(folds, pos, len(y) - pos)
        p_clin = oof_predictions(Xc, y, len(clin), 0, 0, k, repeats, n_pca, seed)
        if feats is not None:
            Xr = np.concatenate([Xc, feats[keep]], axis=1)
            p_comb = oof_predictions(Xr, y, len(clin), n_embed, n_meas, k, repeats, n_pca, seed)
        else:
            p_comb = p_clin
        entry.update(compare(y, p_clin, p_comb, n_boot, seed))
        if feats is not None and permutations > 0:
            from sklearn.metrics import roc_auc_score
            base = roc_auc_score(y, p_clin)
            observed = entry["auc_gain"]
            rng = np.random.default_rng(seed)
            null = []
            t0 = time.time()
            for i in range(permutations):
                shuffled = feats[keep][rng.permutation(len(y))]
                p_null = oof_predictions(np.concatenate([Xc, shuffled], axis=1), y, len(clin), n_embed, n_meas,
                                         k, 1, n_pca, seed + 1000 + i)
                null.append(roc_auc_score(y, p_null) - base)
                if (i + 1) % 50 == 0:
                    print(f"  {target}: {i + 1}/{permutations} permutations ({time.time() - t0:.0f}s)", flush=True)
            null = np.array(null)
            p_value = float((1 + np.sum(null >= observed)) / (1 + permutations))
            entry["permutation_test"] = {"n": permutations, "p_value": round(p_value, 4),
                                         "null_gain_mean": round(float(null.mean()), 3),
                                         "null_gain_95th": round(float(np.percentile(null, 95)), 3)}
            entry["retina_adds_value"] = bool(p_value < 0.05 and entry["auc_gain_95ci"][0] > 0)
        else:
            entry["retina_adds_value"] = None  # not tested
        report["targets"][target] = entry
        with open(os.path.join(out, f"oof_{target}.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["patient_id", "label", "p_clinical", "p_combined"])
            for pid, yy, a, b in zip(np.array(pids)[keep], y, p_clin, p_comb):
                w.writerow([pid, yy, round(float(a), 5), round(float(b), 5)])
        print(f"{target}: n={len(y)} pos={pos} AUC clinical {entry['clinical']['auc']} "
              f"combined {entry['combined']['auc']} gain {entry['auc_gain']} {entry['auc_gain_95ci']}")
        # Official test split, if the dataset has one: train on everyone else.
        splits = np.array([r.get("split", "") for r in first])[keep]
        if (splits == "test").sum() >= 20 and feats is not None:
            from sklearn.metrics import roc_auc_score
            te, tr = splits == "test", splits != "test"
            Xr_all = np.concatenate([Xc, feats[keep]], axis=1)
            mc = _pipeline(len(clin), 0, 0, n_pca, seed).fit(Xc[tr], y[tr])
            mr = _pipeline(len(clin), n_embed, n_meas, n_pca, seed).fit(Xr_all[tr], y[tr])
            pc, pr = mc.predict_proba(Xc[te])[:, 1], mr.predict_proba(Xr_all[te])[:, 1]
            if len(np.unique(y[te])) == 2:
                entry["official_test_split"] = {"n": int(te.sum()), "positives": int(y[te].sum()),
                                                **compare(y[te], pc, pr, n_boot, seed)}
        if save and feats is not None:
            import joblib
            final = _pipeline(len(clin), n_embed, n_meas, n_pca, seed).fit(
                np.concatenate([Xc, feats[keep]], axis=1), y)
            joblib.dump({"model": final, "clinical_inputs": clin, "n_embed": n_embed, "n_measures": n_meas,
                         "measure_names": MEASURE_NAMES if n_meas else [], "target": target,
                         "dataset": report.get("dataset"), "validation": entry},
                        os.path.join(out, f"model_{target}.joblib"))

    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write(markdown(report))
    return report


def markdown(report: Dict) -> str:
    lines = [f"Patients: {report['patients']}, photos: {report['photos']}. "
             f"{report['folds']}-fold patient-level cross-validation, repeated {report['repeats']} times. "
             f"Retinal features: {', '.join(report['retinal_features']) or 'none'}.", "",
             "| Target | n (positives) | AUC, clinical only | AUC, clinical + retina | AUC gain (95% CI) | Permutation p | Retina adds value |",
             "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |"]
    for t, e in report["targets"].items():
        if "skipped" in e:
            lines.append(f"| {t} | {e['n']} ({e['positives']}) | skipped: {e['skipped']} | | | | |")
            continue
        c, r = e["clinical"], e["combined"]
        lines.append(f"| {t} | {e['n']} ({e['positives']}) | {c['auc']} ({c['auc_95ci'][0]}-{c['auc_95ci'][1]}) | "
                     f"{r['auc']} ({r['auc_95ci'][0]}-{r['auc_95ci'][1]}) | {e['auc_gain']:+.3f} "
                     f"({e['auc_gain_95ci'][0]:+.3f} to {e['auc_gain_95ci'][1]:+.3f}) | "
                     f"{e.get('permutation_test', {}).get('p_value', 'not run')} | "
                     f"{'yes' if e['retina_adds_value'] else 'not tested' if e['retina_adds_value'] is None else 'not shown'} |")
    for t, e in report["targets"].items():
        ts = e.get("official_test_split")
        if ts:
            lines.append("")
            lines.append(f"Official test split for {t} ({ts['n']} patients, {ts['positives']} positive): "
                         f"AUC clinical only {ts['clinical']['auc']} ({ts['clinical']['auc_95ci'][0]}-{ts['clinical']['auc_95ci'][1]}), "
                         f"clinical + retina {ts['combined']['auc']} ({ts['combined']['auc_95ci'][0]}-{ts['combined']['auc_95ci'][1]}), "
                         f"gain {ts['auc_gain']:+.3f} ({ts['auc_gain_95ci'][0]:+.3f} to {ts['auc_gain_95ci'][1]:+.3f}).")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--mbrset")
    src.add_argument("--cimt")
    src.add_argument("--manifest")
    ap.add_argument("--targets", help="comma-separated 0/1 target columns (manifest)")
    ap.add_argument("--clinical", help="comma-separated clinical columns (manifest)", default="age,sex")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-embed", action="store_true", help="skip the encoder features")
    ap.add_argument("--measures", action="store_true", help="add OcuScan's own retinal measurements (slow)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--pca", type=int, default=32)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--min-positives", type=int, default=20)
    ap.add_argument("--permutations", type=int, default=200,
                    help="shuffles of the retinal features for the added-value test (0 to skip)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", action="store_true", help="save final models fitted on all data")
    a = ap.parse_args(argv)
    if 0 < a.permutations < 39:
        print(f"Warning: with {a.permutations} permutations the smallest possible p-value is "
              f"{1 / (a.permutations + 1):.3f}, so no target can reach p < 0.05. Use 39 or more.")
    if a.cimt:
        rows, targets, clinical = load_cimt(a.cimt), ["cimt_thick"], ["age", "sex"]
    elif a.mbrset:
        rows, targets, clinical = load_mbrset(a.mbrset), (a.targets.split(",") if a.targets else MBRSET_TARGETS), MBRSET_CLINICAL
    else:
        if not a.targets:
            ap.error("--targets is required with --manifest")
        targets, clinical = a.targets.split(","), a.clinical.split(",")
        rows = load_manifest(a.manifest, list(dict.fromkeys(targets + clinical)))
    print(f"{len(rows)} photos from {len({r['patient_id'] for r in rows})} patients")
    report = run(rows, targets, clinical, a.out, not a.no_embed, a.measures, a.folds, a.repeats, a.pca,
                 a.bootstrap, a.seed, a.save, a.min_positives, a.permutations,
                 "China-Fundus-CIMT" if a.cimt else "mBRSET" if a.mbrset else os.path.basename(a.manifest))
    print("\n" + markdown(report))


if __name__ == "__main__":
    main()
