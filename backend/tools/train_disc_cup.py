"""
Train the optic disc + cup model on PAPILA and save it where OcuScan picks it
up: backend/model/disc_cup_unet.pth (+ .json).

Dataset: PAPILA, 488 fundus photos (both eyes of 244 patients) with optic
disc and cup contours from two experts and a clinical glaucoma diagnosis.
  Kovalyk et al., Sci Data 9:291 (2022), https://doi.org/10.1038/s41597-022-01388-1
  Images are 30-degree fields centred on the disc (Topcon TRC-NW400).
  Layout (as downloaded): <root>/FundusImages/RET###OD.jpg,
                          <root>/ExpertsSegmentations/**/RET###OD*disc*exp1*.txt (x y node coordinates)

The split is by patient (both eyes of a patient stay on the same side), and
the test set is scored through the app's real inference path
(OpticDiscSegmentor), against both experts, next to the classical method.

Usage (from backend/):
    python tools/train_disc_cup.py --papila /path/to/PAPILA --iters 2000
"""
import argparse
import glob
import json
import os
import random
import re
import sys
import tempfile
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BACKEND)
from segmentation.preprocessing import RetinalPreprocessor  # noqa: E402
from segmentation.models.disc_cup import (DEFAULT_CONFIG, build_disc_cup_model, crop_roi,  # noqa: E402
                                          roi_to_tensor)

CANVAS = 512


def read_contour(path):
    nums = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", open(path).read())]
    pts = np.array(nums[: len(nums) // 2 * 2], dtype=np.float32).reshape(-1, 2)
    return pts


def contour_mask(pts, shape):
    m = np.zeros(shape, np.uint8)
    if len(pts) >= 3:
        cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    return m


def find_papila(root):
    imgs = sorted(glob.glob(os.path.join(root, "**", "FundusImages", "*.jp*g"), recursive=True))
    txts = glob.glob(os.path.join(root, "**", "*.txt"), recursive=True)
    items = []
    for p in imgs:
        stem = os.path.splitext(os.path.basename(p))[0]  # e.g. RET002OD
        def pick(kind, exp):
            c = [t for t in txts if stem.lower() in os.path.basename(t).lower()
                 and kind in os.path.basename(t).lower() and exp in os.path.basename(t).lower()]
            return c[0] if c else None
        d1, c1, d2, c2 = pick("disc", "exp1"), pick("cup", "exp1"), pick("disc", "exp2"), pick("cup", "exp2")
        if d1 and c1:
            m = re.search(r"RET(\d+)(OD|OS)", stem, re.I)
            items.append({"image": p, "disc1": d1, "cup1": c1, "disc2": d2, "cup2": c2,
                          "patient": m.group(1) if m else stem, "eye": (m.group(2).upper() if m else "")})
    return items


def to_canvas(img, masks, pre):
    canvas = pre.standardize_size(img, CANVAS)
    cm = [pre.standardize_size(m * 255, CANVAS, cv2.INTER_NEAREST) > 127 for m in masks]
    return canvas, cm


def vcdr(disc, cup):
    dr, cr = np.where(disc.any(axis=1))[0], np.where(cup.any(axis=1))[0]
    if len(dr) == 0 or len(cr) == 0:
        return None
    return (cr[-1] - cr[0] + 1) / (dr[-1] - dr[0] + 1)


def dice(a, b):
    a, b = a > 0, b > 0
    s = a.sum() + b.sum()
    return 2 * (a & b).sum() / s if s else 1.0


def load(items, pre):
    out = []
    for it in items:
        img = cv2.imread(it["image"])
        if img is None:
            continue
        shape = img.shape[:2]
        masks = [contour_mask(read_contour(it["disc1"]), shape), contour_mask(read_contour(it["cup1"]), shape)]
        if it["disc2"] and it["cup2"]:
            masks += [contour_mask(read_contour(it["disc2"]), shape), contour_mask(read_contour(it["cup2"]), shape)]
        canvas, cm = to_canvas(img, masks, pre)
        ys, xs = np.nonzero(cm[0])
        if len(xs) == 0:
            continue
        out.append({**it, "canvas": canvas, "disc": cm[0], "cup": cm[1] & cm[0],
                    "disc2": cm[2] if len(cm) > 2 else None, "cup2": (cm[3] & cm[2]) if len(cm) > 2 else None,
                    "center": (float(xs.mean()), float(ys.mean())), "dd": float(ys.max() - ys.min() + 1)})
    return out


def sample(d, cfg):
    dd = d["dd"]
    c = (d["center"][0] + random.gauss(0, 0.15 * dd), d["center"][1] + random.gauss(0, 0.15 * dd))
    side = cfg["roi_scale"] * dd * random.uniform(0.7, 1.45)
    img = d["canvas"]
    if random.random() < 0.5:  # brightness / contrast / gamma
        img = np.clip(((img / 255.0) ** random.uniform(0.7, 1.4)) * 255 * random.uniform(0.8, 1.2), 0, 255).astype(np.uint8)
    crop, box = crop_roi(img, c, side)
    dm, _ = crop_roi(d["disc"].astype(np.uint8), c, side)
    cmk, _ = crop_roi(d["cup"].astype(np.uint8), c, side)
    size = int(cfg["input_size"])
    if random.random() < 0.5:
        crop, dm, cmk = crop[:, ::-1], dm[:, ::-1], cmk[:, ::-1]
    if random.random() < 0.3:
        crop = cv2.GaussianBlur(np.ascontiguousarray(crop), (0, 0), random.uniform(0.5, 1.5))
    x = roi_to_tensor(np.ascontiguousarray(crop), size)
    y = np.stack([cv2.resize(np.ascontiguousarray(m), (size, size), interpolation=cv2.INTER_NEAREST) for m in (dm, cmk)])
    return x, torch.from_numpy(y.astype(np.float32))


def loss_fn(p, y):
    bce = F.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), y)
    inter = (p * y).sum(dim=(2, 3))
    d = 1 - (2 * inter + 1) / (p.sum(dim=(2, 3)) + y.sum(dim=(2, 3)) + 1)
    return bce + d.mean()


def evaluate(segmentor, data):
    """Score through the app's own segmentor on the 512 canvas (where it works)."""
    rows = []
    for d in data:
        b = cv2.imencode(".png", d["canvas"])[1].tobytes()
        r = segmentor.segment(b)
        row = {"measurable": bool(r["cdr_measurable"]), "found": bool(r["disc_found"])}
        if r["disc_found"]:
            row["disc_dice"] = dice(r["disc_mask"], d["disc"])
        if r["cdr_measurable"]:
            row["cup_dice"] = dice(r["cup_mask"], d["cup"])
            gt = vcdr(d["disc"], d["cup"])
            row["vcdr_abs_err"] = abs(r["vcdr"] - gt) if gt is not None else None
            if d["disc2"] is not None:
                gt2 = vcdr(d["disc2"], d["cup2"])
                row["vcdr_abs_err_exp2"] = abs(r["vcdr"] - gt2) if gt2 is not None else None
        if d["disc2"] is not None:
            a, b2 = vcdr(d["disc"], d["cup"]), vcdr(d["disc2"], d["cup2"])
            row["inter_expert_vcdr_err"] = abs(a - b2) if a is not None and b2 is not None else None
        row["vcdr_pred"] = r["vcdr"]
        rows.append(row)

    def mean(k):
        v = [r[k] for r in rows if r.get(k) is not None]
        return round(float(np.mean(v)), 4) if v else None
    return {"n_images": len(rows), "disc_found_rate": mean("found"), "cdr_measurable_rate": mean("measurable"),
            "disc_dice": mean("disc_dice"), "cup_dice": mean("cup_dice"),
            "vcdr_mae_vs_expert1": mean("vcdr_abs_err"), "vcdr_mae_vs_expert2": mean("vcdr_abs_err_exp2"),
            "inter_expert_vcdr_mae": mean("inter_expert_vcdr_err")}, rows


def choose_vcdr_thresholds(train, root):
    try:
        from tools.evaluate_glaucoma_papila import diagnoses
        dx = diagnoses(root)
    except Exception as e:  # no clinical data: keep the assessor's defaults
        print("No clinical data for thresholds:", e)
        return {"vcdr_refer": None, "vcdr_borderline": None}
    v, y = [], []
    for d in train:
        lab = dx.get((d["patient"].zfill(3), d["eye"]))
        g = vcdr(d["disc"], d["cup"])
        if lab in (0, 1) and g is not None:
            v.append(g); y.append(lab)
    v, y = np.array(v), np.array(y)
    if len(set(y)) < 2:
        return {"vcdr_refer": None, "vcdr_borderline": None}
    grid = np.round(np.arange(0.35, 0.76, 0.05), 2)
    best = max(grid, key=lambda t: (v[y == 1] >= t).mean() + (v[y == 0] < t).mean())
    return {"vcdr_refer": float(best), "vcdr_borderline": float(round(best - 0.05, 2))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--papila", required=True)
    ap.add_argument("--out", default=os.path.join(BACKEND, "model", "disc_cup_unet.pth"))
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--fov-deg", type=float, default=30.0, help="camera field of view of the dataset (PAPILA: 30)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    os.environ["OCUSCAN_CAMERA_FOV_DEG"] = str(args.fov_deg)  # the app's disc-size prior must match the camera

    items = find_papila(args.papila)
    if not items:
        sys.exit("No PAPILA images with expert contours found.")
    patients = sorted({it["patient"] for it in items})
    test_p = set(patients[::5])  # 20% of patients, deterministic
    tr_items = [it for it in items if it["patient"] not in test_p]
    te_items = [it for it in items if it["patient"] in test_p]
    if args.limit:
        tr_items, te_items = tr_items[:args.limit], te_items[:max(2, args.limit // 4)]
    pre = RetinalPreprocessor()
    t0 = time.time()
    train, test = load(tr_items, pre), load(te_items, pre)
    print(f"train {len(train)} images / test {len(test)} images ({len(test_p)} patients), loaded in {time.time() - t0:.0f}s")

    cfg = dict(DEFAULT_CONFIG)
    model = build_disc_cup_model(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.iters))
    model.train()
    t0 = time.time()
    for it in range(1, args.iters + 1):
        xs, ys = zip(*[sample(random.choice(train), cfg) for _ in range(args.batch)])
        loss = loss_fn(model(torch.stack(xs)), torch.stack(ys))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % 100 == 0 or it == args.iters:
            print(f"iter {it}/{args.iters} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
    model.eval()

    # Referral cut-off on this annotation scale, from TRAINING patients only:
    # the threshold with the best sensitivity + specificity on expert VCDR.
    cfg.update(choose_vcdr_thresholds(train, args.papila))
    print("VCDR thresholds (from training patients):", cfg["vcdr_refer"], cfg["vcdr_borderline"])

    from segmentation.optic_disc_segmentor import OpticDiscSegmentor
    with tempfile.TemporaryDirectory() as tmp:
        tmp_model = os.path.join(tmp, "disc_cup_unet.pth")
        torch.save(model.state_dict(), tmp_model)
        with open(os.path.join(tmp, "disc_cup_unet.json"), "w") as f:
            json.dump(cfg, f)
        trained_metrics, _ = evaluate(OpticDiscSegmentor(tmp_model), test)
    classical_metrics, _ = evaluate(OpticDiscSegmentor(), test)
    print("TEST (trained model):", json.dumps(trained_metrics))
    print("TEST (classical method):", json.dumps(classical_metrics))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(model.state_dict(), args.out)
    side = {**cfg, "trained_on": f"PAPILA, {len(train)} images ({len(patients) - len(test_p)} patients)",
            "test_metrics": trained_metrics, "classical_test_metrics": classical_metrics,
            "dataset_fov_deg": args.fov_deg, "iters": args.iters}
    with open(os.path.splitext(args.out)[0] + ".json", "w") as f:
        json.dump(side, f, indent=2)
    print("saved", args.out)
    return side


if __name__ == "__main__":
    main()
