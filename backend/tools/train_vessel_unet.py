"""
Train the retinal vessel U-Net on FIVES (or any folder of image/mask pairs)
and save it where OcuScan picks it up: backend/model/vessel_unet.pth (+ .json).

Dataset: FIVES, 800 colour fundus photos with manual vessel masks
  Jin et al., Sci Data 9:475 (2022), https://doi.org/10.1038/s41597-022-01564-3
  Expected layout (as downloaded):  <root>/train/Original/*.png, <root>/train/Ground truth/*.png,
                                    <root>/test/Original/*.png,  <root>/test/Ground truth/*.png
  Other datasets: pass --train-images/--train-masks/--test-images/--test-masks.

Images go through exactly the preprocessing the app uses at inference
(green channel, CLAHE, illumination normalisation, 512 px canvas), so the
trained model plugs straight in.

Usage (from backend/):
    python tools/train_vessel_unet.py --fives /path/to/FIVES --iters 3000
    # quick smoke test: --iters 20 --limit 8
"""
import argparse
import glob
import json
import os
import random
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BACKEND)
from segmentation.preprocessing import RetinalPreprocessor  # noqa: E402
from segmentation.models.vessel_unet import VesselUNet  # noqa: E402
from segmentation.vessel_segmentor import VesselSegmentor  # noqa: E402

IMG_EXT = ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff", "*.bmp", "*.gif")


def _files(folder):
    out = []
    for e in IMG_EXT:
        out += glob.glob(os.path.join(folder, e)) + glob.glob(os.path.join(folder, e.upper()))
    return sorted(set(out))


def _find_dir(root, split, keyword):
    for d in glob.glob(os.path.join(root, "**", "*"), recursive=True):
        if os.path.isdir(d) and keyword in os.path.basename(d).lower() and \
                split in os.path.relpath(d, root).lower().split(os.sep)[0:3]:
            return d
    return None


def pairs(img_dir, mask_dir):
    masks = {os.path.splitext(os.path.basename(m))[0].lower(): m for m in _files(mask_dir)}
    out = []
    for p in _files(img_dir):
        stem = os.path.splitext(os.path.basename(p))[0].lower()
        m = masks.get(stem) or masks.get(stem.replace("_training", "_manual1").replace("_test", "_manual1"))
        if m:
            out.append((p, m))
    return out


def load(pairs_list, pre):
    data = []
    for img_p, mask_p in pairs_list:
        with open(img_p, "rb") as f:
            prep = pre.preprocess_for_vessel_segmentation(f.read())
        gt = cv2.imread(mask_p, cv2.IMREAD_GRAYSCALE)
        if gt is None:
            gt = np.array(__import__("PIL.Image", fromlist=["Image"]).open(mask_p).convert("L"))
        gt = pre.standardize_size((gt > 127).astype(np.uint8) * 255, prep["processed"].shape[0], cv2.INTER_NEAREST) > 127
        data.append({"x": prep["processed"].astype(np.float32), "y": gt.astype(np.float32),
                     "fov": prep["fov_mask"].astype(bool), "path": img_p})
    return data


def batch(data, n, crop):
    xs, ys, ms = [], [], []
    for _ in range(n):
        d = random.choice(data)
        H = d["x"].shape[0]
        for _try in range(10):
            y0, x0 = random.randint(0, H - crop), random.randint(0, H - crop)
            if d["fov"][y0:y0 + crop, x0:x0 + crop].mean() > 0.3:
                break
        x = d["x"][y0:y0 + crop, x0:x0 + crop].copy()
        y = d["y"][y0:y0 + crop, x0:x0 + crop].copy()
        m = d["fov"][y0:y0 + crop, x0:x0 + crop].astype(np.float32)
        k = random.randint(0, 3)
        x, y, m = np.rot90(x, k), np.rot90(y, k), np.rot90(m, k)
        if random.random() < 0.5:
            x, y, m = x[:, ::-1], y[:, ::-1], m[:, ::-1]
        x = np.clip(x ** random.uniform(0.7, 1.4) * random.uniform(0.85, 1.15), 0, 1)
        xs.append(x.copy()); ys.append(y.copy()); ms.append(m.copy())
    t = lambda a: torch.from_numpy(np.stack(a)[:, None])
    return t(xs), t(ys), t(ms)


def loss_fn(p, y, m):
    bce = (F.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), y, reduction="none") * m).sum() / m.sum().clamp(min=1)
    inter = (p * y * m).sum()
    dice = 1 - (2 * inter + 1) / ((p * m).sum() + (y * m).sum() + 1)
    return bce + dice


def predict(model, x):
    with torch.no_grad():
        return model(torch.from_numpy(x)[None, None])[0, 0].numpy()


def metrics(prob, gt, fov, thr):
    p, g = prob[fov] > thr, gt[fov] > 0.5
    tp, fp, fn, tn = (p & g).sum(), (p & ~g).sum(), (~p & g).sum(), (~p & ~g).sum()
    return {"dice": 2 * tp / max(2 * tp + fp + fn, 1), "sensitivity": tp / max(tp + fn, 1),
            "specificity": tn / max(tn + fp, 1), "accuracy": (tp + tn) / max(tp + tn + fp + fn, 1)}


def evaluate(prob_fn, data, thr):
    from sklearn.metrics import roc_auc_score
    rows, aucs = [], []
    for d in data:
        prob = prob_fn(d)
        rows.append(metrics(prob, d["y"], d["fov"], thr))
        g = d["y"][d["fov"]] > 0.5
        if 0 < g.sum() < g.size:
            idx = np.random.default_rng(0).choice(g.size, size=min(g.size, 50000), replace=False)
            aucs.append(roc_auc_score(g[idx], prob[d["fov"]][idx]))
    out = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]}
    out["auc"] = round(float(np.mean(aucs)), 4) if aucs else None
    out["n_images"] = len(data)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fives", help="FIVES root folder")
    ap.add_argument("--train-images"); ap.add_argument("--train-masks")
    ap.add_argument("--test-images"); ap.add_argument("--test-masks")
    ap.add_argument("--out", default=os.path.join(BACKEND, "model", "vessel_unet.pth"))
    ap.add_argument("--features", default="16,32,64,128")
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--limit", type=int, default=0, help="use only N images per split (smoke tests)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    if args.fives:
        tr_i, tr_m = _find_dir(args.fives, "train", "original"), _find_dir(args.fives, "train", "ground")
        te_i, te_m = _find_dir(args.fives, "test", "original"), _find_dir(args.fives, "test", "ground")
    else:
        tr_i, tr_m, te_i, te_m = args.train_images, args.train_masks, args.test_images, args.test_masks
    if not all([tr_i, tr_m, te_i, te_m]):
        sys.exit("Could not find train/test image and mask folders.")
    train_pairs, test_pairs = pairs(tr_i, tr_m), pairs(te_i, te_m)
    if args.limit:
        random.shuffle(train_pairs); train_pairs, test_pairs = train_pairs[:args.limit], test_pairs[:args.limit]
    print(f"train pairs: {len(train_pairs)}  test pairs: {len(test_pairs)}")
    pre = RetinalPreprocessor()
    t0 = time.time()
    train = load(train_pairs, pre)
    n_val = max(1, len(train) // 10)
    val, train = train[:n_val], train[n_val:] or train
    test = load(test_pairs, pre)
    print(f"loaded in {time.time() - t0:.0f}s")

    feats = [int(f) for f in args.features.split(",")]
    model = VesselUNet(in_channels=1, out_channels=1, features=feats, use_attention=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.iters))
    model.train()
    t0 = time.time()
    for it in range(1, args.iters + 1):
        x, y, m = batch(train, args.batch, args.crop)
        loss = loss_fn(model(x), y, m)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % 100 == 0 or it == args.iters:
            print(f"iter {it}/{args.iters} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
    model.eval()

    # Threshold that maximises Dice on the held-out validation images
    probs = [predict(model, d["x"]) for d in val]
    best = max(np.arange(0.2, 0.81, 0.05),
               key=lambda t: np.mean([metrics(p, d["y"], d["fov"], t)["dice"] for p, d in zip(probs, val)]))
    thr = float(round(best, 2))

    test_unet = evaluate(lambda d: predict(model, d["x"]), test, thr)
    frangi = VesselSegmentor()
    test_frangi = evaluate(lambda d: frangi._predict_frangi(d["x"]) * d["fov"], test, 0.05)
    print("TEST (U-Net):", json.dumps(test_unet))
    print("TEST (Frangi, current classical method):", json.dumps(test_frangi))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(model.state_dict(), args.out)
    side = {"features": feats, "attention": True, "threshold": thr,
            "trained_on": f"{len(train)} images ({os.path.basename(os.path.abspath(args.fives or tr_i))})",
            "test_metrics": test_unet, "frangi_test_metrics": test_frangi,
            "iters": args.iters, "crop": args.crop, "input": "green+CLAHE+illumination-normalised, 512px canvas"}
    with open(os.path.splitext(args.out)[0] + ".json", "w") as f:
        json.dump(side, f, indent=2)
    print("saved", args.out)
    return side


if __name__ == "__main__":
    main()
