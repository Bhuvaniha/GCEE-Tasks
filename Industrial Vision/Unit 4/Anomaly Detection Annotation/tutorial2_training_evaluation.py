#!/usr/bin/env python3
"""Tutorial 2: Training and evaluation on an industrial-style dataset.

Companion to the presentation "Training and evaluation on industrial datasets".
It uses a tiny MVTec-style folder layout, so the same code is a good starting
point for real datasets such as MVTec AD.

What you will do
  Part A  Anomaly detection trained on good images only (a mini PatchCore idea).
          Measure image AUROC, pixel AUROC, and pick a threshold on validation data.
  Part B  A supervised classifier with class weights, and why accuracy misleads.
  Part C  Segmentation metrics (IoU, Dice) and error analysis by defect type.

Setup
  pip install numpy opencv-python scikit-learn
  unzip sample_images_topic2.zip     (creates the sample_images_topic2 folder)
  python tutorial2_training_evaluation.py

Results are written to the outputs_topic2 folder.
This runs on a CPU in well under a minute. No deep learning library is needed.
"""
import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

HERE = Path(__file__).resolve().parent
DEFECTS = ("scratch", "stain", "dent")


# ---------------------------------------------------------------- data loading
def read_gray(path):
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)


def load_dataset(root):
    """Return dicts with train-good images and a list of test records."""
    train = [read_gray(p) for p in sorted((root / "train" / "good").glob("*.png"))]
    test = []
    for p in sorted((root / "test" / "good").glob("*.png")):
        img = read_gray(p)
        test.append({"img": img, "mask": np.zeros_like(img), "label": 0, "type": "good", "name": p.name})
    for d in DEFECTS:
        for p in sorted((root / "test" / d).glob("*.png")):
            mask = read_gray(root / "ground_truth" / d / f"{p.stem}_mask.png")
            test.append({"img": read_gray(p), "mask": mask, "label": 1, "type": d, "name": f"{d}/{p.name}"})
    return train, test


# ---------------------------------------------------------------- Part A: anomaly detection
PATCH, STRIDE = 8, 4


def patch_features(img):
    """Cut an image into small patches. Normalize the image first so that
    lighting drift between parts does not look like a defect."""
    x = (img.astype(np.float32) - img.mean()) / (img.std() + 1e-6)
    h, w = x.shape
    rows = range(0, h - PATCH + 1, STRIDE)
    cols = range(0, w - PATCH + 1, STRIDE)
    feats = [x[r:r + PATCH, c:c + PATCH].reshape(-1) for r in rows for c in cols]
    return np.array(feats, np.float32), (len(rows), len(cols))


class PatchMemoryDetector:
    """Store patch features of good images; score a test patch by its distance
    to the closest stored patch. Far from every good patch means anomalous."""

    def __init__(self, n_components=16, memory_size=20000, seed=0):
        self.pca = PCA(n_components=n_components, random_state=seed)
        self.memory_size = memory_size
        self.rng = np.random.default_rng(seed)

    def fit(self, good_images):
        feats = np.vstack([patch_features(im)[0] for im in good_images])
        z = self.pca.fit_transform(feats)
        keep = self.rng.choice(len(z), size=min(self.memory_size, len(z)), replace=False)
        self.nn = NearestNeighbors(n_neighbors=1).fit(z[keep])
        return self

    def anomaly_map(self, img):
        feats, (nr, nc) = patch_features(img)
        dist, _ = self.nn.kneighbors(self.pca.transform(feats))
        amap = dist.reshape(nr, nc).astype(np.float32)
        amap = cv2.resize(amap, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
        return cv2.GaussianBlur(amap, (0, 0), 2)


def iou_dice(pred, truth):
    pred, truth = pred > 0, truth > 0
    inter = (pred & truth).sum()
    union = (pred | truth).sum()
    total = pred.sum() + truth.sum()
    return (inter / union if union else 1.0), (2 * inter / total if total else 1.0)


# ---------------------------------------------------------------- Part B: supervised baseline
def handcrafted_features(img):
    """Three simple, whole-image statistics.

    They are deliberately basic so the classifier makes some mistakes, which
    gives you something to analyze. Try adding gradient or percentile features
    and watch the errors change.
    """
    f = img.astype(np.float32)
    high = f - cv2.GaussianBlur(f, (0, 0), 4)          # remove slow brightness drift
    local_mean = cv2.blur(high, (15, 15))
    return np.array([high.std(), f.std(), np.abs(local_mean).max()], np.float32)


def report(name, y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    acc = (tp + tn) / (tp + tn + fp + fn)
    print(f"  {name:<22} accuracy={acc:.2f}  recall={recall_score(y_true, y_pred, zero_division=0):.2f}  "
          f"precision={precision_score(y_true, y_pred, zero_division=0):.2f}  "
          f"F1={f1_score(y_true, y_pred, zero_division=0):.2f}  (missed={fn}, false alarms={fp})")


def save_maps(out, detector, records, threshold, n=6):
    """Save a contact sheet: image | anomaly map | thresholded prediction | truth."""
    rows = []
    for rec in records[:n]:
        amap = detector.anomaly_map(rec["img"])
        heat = cv2.applyColorMap(np.clip(amap / (amap.max() + 1e-6) * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
        pred = ((amap > threshold) * 255).astype(np.uint8)
        row = [cv2.cvtColor(rec["img"], cv2.COLOR_GRAY2BGR), heat,
               cv2.cvtColor(pred, cv2.COLOR_GRAY2BGR), cv2.cvtColor(rec["mask"], cv2.COLOR_GRAY2BGR)]
        rows.append(np.hstack(row))
    cv2.imwrite(str(out / "partA_anomaly_maps.png"), np.vstack(rows))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Tutorial 2: training and evaluation")
    ap.add_argument("--data", default=str(HERE / "sample_images_topic2"))
    ap.add_argument("--out", default=str(HERE / "outputs_topic2"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    root, out = Path(args.data), Path(args.out)
    if not (root / "train" / "good").exists():
        raise SystemExit(f"Cannot find {root}/train/good. Unzip sample_images_topic2.zip first.")
    out.mkdir(parents=True, exist_ok=True)

    train_good, test = load_dataset(root)
    print(f"Loaded {len(train_good)} train-good images and {len(test)} test images "
          f"({sum(r['label'] for r in test)} defective)")

    # ===== Part A: train on good images only =====================================
    print("\nPart A: anomaly detection (no defect labels used for training)")
    # Keep some good images away from training: they set the threshold later.
    fit_imgs, val_imgs = train_test_split(train_good, test_size=0.2, random_state=args.seed)
    det = PatchMemoryDetector(seed=args.seed).fit(fit_imgs)

    for rec in test:
        rec["map"] = det.anomaly_map(rec["img"])
        rec["score"] = float(rec["map"].max())          # image score = worst patch
    val_maps = [det.anomaly_map(im) for im in val_imgs]
    val_scores = [m.max() for m in val_maps]

    y = np.array([r["label"] for r in test])
    s = np.array([r["score"] for r in test])
    print(f"  image AUROC = {roc_auc_score(y, s):.3f}   average precision = {average_precision_score(y, s):.3f}")
    for d in DEFECTS:                                   # slice by defect type
        idx = [i for i, r in enumerate(test) if r["type"] in (d, "good")]
        print(f"    {d:<8} image AUROC = {roc_auc_score(y[idx], s[idx]):.3f}")

    defective = [r for r in test if r["label"] == 1]
    pix_scores = np.concatenate([r["map"].ravel() for r in test])
    pix_truth = np.concatenate([(r["mask"] > 0).ravel() for r in test])
    print(f"  pixel AUROC = {roc_auc_score(pix_truth, pix_scores):.3f}")

    # Threshold chosen on VALIDATION data only: slightly above the worst good image.
    thr_img = float(np.max(val_scores)) * 1.05
    pred = (s > thr_img).astype(int)
    print(f"  Threshold from validation = {thr_img:.3f}")
    report("at that threshold", y, pred)
    for d in DEFECTS:
        idx = [i for i, r in enumerate(test) if r["type"] == d]
        print(f"    recall on {d:<8} = {pred[idx].mean():.2f}")
    print("  A strict threshold gives few false alarms but misses defects. Quote results at a")
    print("  fixed operating point, for example recall at a set false-alarm rate:")
    fpr, tpr, _ = roc_curve(y, s)
    for target in (0.05, 0.10, 0.20):
        print(f"    recall at <= {target:.0%} false alarms = {tpr[fpr <= target].max():.2f}")

    # ===== Part C (first half): segmentation quality from the same maps ============
    thr_pix = float(np.percentile(np.concatenate([m.ravel() for m in val_maps]), 99.9))
    ious, dices = zip(*[iou_dice(r["map"] > thr_pix, r["mask"]) for r in defective])
    print(f"\nPart C: segmentation from the anomaly maps (pixel threshold {thr_pix:.3f})")
    print(f"  mean IoU = {np.mean(ious):.2f}   mean Dice = {np.mean(dices):.2f}   "
          "(small, thin defects are the hardest)")
    save_maps(out, det, [r for r in test if r["label"] == 1][::4], thr_pix)
    print("  saved partA_anomaly_maps.png (image | anomaly map | prediction | ground truth)")

    # ===== Part B: supervised classifier ==========================================
    print("\nPart B: supervised classifier on simple image statistics")
    all_imgs = train_good + [r["img"] for r in test]
    all_y = np.array([0] * len(train_good) + [r["label"] for r in test])
    all_t = ["good"] * len(train_good) + [r["type"] for r in test]
    X = np.array([handcrafted_features(im) for im in all_imgs])
    idx = np.arange(len(all_y))
    # Split BEFORE any tuning. In real data, group by part or batch here.
    i_tr, i_tmp = train_test_split(idx, test_size=0.4, stratify=all_y, random_state=args.seed)
    i_val, i_te = train_test_split(i_tmp, test_size=0.5, stratify=all_y[i_tmp], random_state=args.seed)
    print(f"  split sizes: train={len(i_tr)} val={len(i_val)} test={len(i_te)}; "
          f"defective share = {all_y.mean():.0%}")

    mu, sd = X[i_tr].mean(0), X[i_tr].std(0) + 1e-6      # scale using training data only
    Z = (X - mu) / sd
    majority = np.zeros_like(all_y[i_te])
    print("  Test-set results:")
    report("always say 'good'", all_y[i_te], majority)
    for name, cw in (("no class weights", None), ("balanced weights", "balanced")):
        clf = LogisticRegression(class_weight=cw, max_iter=1000).fit(Z[i_tr], all_y[i_tr])
        report(name, all_y[i_te], clf.predict(Z[i_te]))
    print("  Note how the 'always good' baseline scores high accuracy but catches no defects.")

    # Threshold chosen on the validation split (best F1), then checked once on test.
    # In a real plant you would pick the point from the cost of a miss versus a false alarm.
    clf = LogisticRegression(class_weight="balanced", max_iter=1000).fit(Z[i_tr], all_y[i_tr])
    p_val, p_te = clf.predict_proba(Z[i_val])[:, 1], clf.predict_proba(Z[i_te])[:, 1]
    candidates = np.unique(np.concatenate([[0.5], p_val]))
    best = max(candidates, key=lambda t: (f1_score(all_y[i_val], p_val >= t, zero_division=0), t))
    report("val-tuned threshold", all_y[i_te], (p_te >= best).astype(int))
    print(f"  (validation picked threshold {best:.2f}; with so few validation images this is noisy)")

    # ===== Part C (second half): error analysis ====================================
    print("\nPart C: error analysis on the test split (balanced model, tuned threshold)")
    wrong = [i for i, p in zip(i_te, p_te >= best) if int(p) != all_y[i]]
    if not wrong:
        print("  No errors on this small split. Try another --seed.")
    errors = Counter(("missed defect" if all_y[i] == 1 else "false alarm", all_t[i]) for i in wrong)
    for (kind, typ), n in sorted(errors.items()):
        print(f"  {kind:<14} true type = {typ:<8} x {n}")
    print("  Next step: open these images, group the errors by cause, and check the labels.")
    print(f"\nDone. See {out}")


if __name__ == "__main__":
    main()
