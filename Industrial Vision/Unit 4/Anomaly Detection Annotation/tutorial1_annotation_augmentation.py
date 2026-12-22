#!/usr/bin/env python3
"""Tutorial 1: Dataset annotation and augmentation for industrial images.

Companion to the presentation "Dataset annotation and augmentation".

What you will do
  1. Read COCO annotations (boxes and polygons) and draw them on the images.
  2. Measure label quality with IoU and Cohen's kappa.
  3. Apply label-preserving augmentations (boxes are recomputed from masks).
  4. Create new defect samples with copy-paste augmentation.
  5. Split first, then augment only the training set, to balance classes.

Setup
  pip install numpy opencv-python scikit-learn
  unzip sample_images_topic1.zip     (creates the sample_images_topic1 folder)
  python tutorial1_annotation_augmentation.py

Results are written to the outputs_topic1 folder. Read the code top to bottom:
each step is a small function with a comment explaining the idea.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------- 1. Reading annotations
def load_coco(data_dir):
    """Return image records, annotations grouped by image id, and category names."""
    coco = json.loads((data_dir / "annotations_coco.json").read_text())
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    by_image = {}
    for a in coco["annotations"]:
        by_image.setdefault(a["image_id"], []).append(a)
    return coco["images"], by_image, cats


def load_pair(data_dir, file_name):
    """Load an image and its mask (all zeros for a good part)."""
    img = cv2.imread(str(data_dir / "images" / file_name), cv2.IMREAD_GRAYSCALE)
    mask_path = data_dir / "masks" / file_name
    mask = (cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask_path.exists() else np.zeros_like(img))
    return img, mask


def draw_annotations(img, anns, cats):
    """Overlay boxes (orange) and polygons (green) on a grayscale image."""
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for a in anns:
        x, y, w, h = [int(v) for v in a["bbox"]]
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 170, 255), 2)
        cv2.putText(vis, cats[a["category_id"]], (x, max(14, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 170, 255), 1, cv2.LINE_AA)
        for seg in a["segmentation"]:
            pts = np.array(seg, np.int32).reshape(-1, 2)
            cv2.polylines(vis, [pts], True, (0, 220, 0), 1, cv2.LINE_AA)
    return vis


# ---------------------------------------------------------------- 2. Label quality
def box_iou(a, b):
    """Intersection over union of two [x, y, w, h] boxes."""
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union else 0.0


def simulate_second_annotator(boxes, labels, rng):
    """Pretend a second person labeled the same images.

    Their boxes are a little off and they disagree on about 10% of the
    image-level labels. This is invented data, used only to show the metrics.
    """
    jittered = []
    for x, y, w, h in boxes:
        dx, dy = rng.normal(0, 0.08 * w), rng.normal(0, 0.08 * h)
        dw, dh = rng.normal(0, 0.12 * w), rng.normal(0, 0.12 * h)
        jittered.append([x + dx, y + dy, max(4, w + dw), max(4, h + dh)])
    flips = rng.random(len(labels)) < 0.10
    return jittered, np.where(flips, 1 - labels, labels)


# ---------------------------------------------------------------- 3. Augmentations
# Each function takes (image, mask, rng) and returns (image, mask).
# The mask moves with the image, so the label is always valid.
def hflip(img, mask, rng):
    return cv2.flip(img, 1), cv2.flip(mask, 1)


def rotate(img, mask, rng, max_deg=25):
    h, w = img.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-max_deg, max_deg), 1.0)
    img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    mask = cv2.warpAffine(mask, m, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    return img, mask


def brightness_contrast(img, mask, rng):
    alpha, beta = rng.uniform(0.8, 1.2), rng.uniform(-20, 20)
    return np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8), mask


def gaussian_noise(img, mask, rng, sigma=6):
    noisy = img.astype(np.float32) + rng.normal(0, sigma, img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8), mask


def blur(img, mask, rng):
    return cv2.GaussianBlur(img, (0, 0), rng.uniform(0.6, 1.2)), mask


def cutout(img, mask, rng, size=40, keep=0.6, tries=20):
    """Hide a square patch, but only if most of the defect stays visible."""
    h, w = img.shape
    total = (mask > 0).sum()
    for _ in range(tries):
        x, y = int(rng.integers(0, w - size)), int(rng.integers(0, h - size))
        left = (mask[y:y + size, x:x + size] > 0).sum()
        if total == 0 or (total - left) / total >= keep:
            out = img.copy()
            out[y:y + size, x:x + size] = int(img.mean())
            return out, mask
    return img, mask


AUGMENTATIONS = {
    "hflip": hflip, "rotate": rotate, "brightness": brightness_contrast,
    "noise": gaussian_noise, "blur": blur, "cutout": cutout,
}


def random_augment(img, mask, rng, n_ops=2):
    """Apply a random chain of augmentations."""
    names = rng.choice(list(AUGMENTATIONS), size=n_ops, replace=False)
    for name in names:
        img, mask = AUGMENTATIONS[name](img, mask, rng)
    return img, mask


def bbox_from_mask(mask):
    """Recompute the box after any geometric change. Returns None if empty."""
    if (mask > 0).sum() == 0:
        return None
    return list(cv2.boundingRect((mask > 0).astype(np.uint8)))


# ---------------------------------------------------------------- 4. Copy-paste
def copy_paste(src_img, src_mask, dst_img, rng):
    """Paste the defect from a defective image onto a clean image.

    A soft mask edge blends the defect into the new texture. Returns the new
    image and its new mask.
    """
    x, y, w, h = cv2.boundingRect((src_mask > 0).astype(np.uint8))
    pad = 6
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(src_img.shape[1], x + w + pad), min(src_img.shape[0], y + h + pad)
    patch = src_img[y0:y1, x0:x1].astype(np.float32)
    patch_mask = src_mask[y0:y1, x0:x1]
    alpha = np.clip(cv2.GaussianBlur((patch_mask > 0).astype(np.float32), (0, 0), 1.5) * 1.5, 0, 1)
    ph, pw = patch.shape
    ty = int(rng.integers(0, dst_img.shape[0] - ph))
    tx = int(rng.integers(0, dst_img.shape[1] - pw))
    out = dst_img.astype(np.float32).copy()
    region = out[ty:ty + ph, tx:tx + pw]
    out[ty:ty + ph, tx:tx + pw] = region * (1 - alpha) + patch * alpha
    new_mask = np.zeros_like(dst_img)
    new_mask[ty:ty + ph, tx:tx + pw] = patch_mask
    return np.clip(out, 0, 255).astype(np.uint8), new_mask


# ---------------------------------------------------------------- helpers
def tile(images, labels, cols=4, scale=1.0):
    """Build a contact sheet from BGR images with a caption on each tile."""
    tiles = []
    for im, text in zip(images, labels):
        im = cv2.resize(im, None, fx=scale, fy=scale)
        cv2.putText(im, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(im, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(im)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)


def with_box(img, mask):
    """Draw the box recomputed from the mask, to prove the label still fits."""
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    box = bbox_from_mask(mask)
    if box:
        x, y, w, h = box
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 170, 255), 2)
    return vis


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Tutorial 1: annotation and augmentation")
    ap.add_argument("--data", default=str(HERE / "sample_images_topic1"))
    ap.add_argument("--out", default=str(HERE / "outputs_topic1"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)
    if not (data / "annotations_coco.json").exists():
        raise SystemExit(f"Cannot find {data}/annotations_coco.json. Unzip sample_images_topic1.zip first.")
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    images, by_image, cats = load_coco(data)
    defective = [r for r in images if r["id"] in by_image]
    good = [r for r in images if r["id"] not in by_image]
    print(f"Loaded {len(images)} images: {len(good)} good, {len(defective)} defective")
    for cid, name in cats.items():
        n = sum(a["category_id"] == cid for lst in by_image.values() for a in lst)
        print(f"  {name}: {n} annotations")

    # Step 1: look at the labels -----------------------------------------------
    sheet_imgs, sheet_txt = [], []
    for rec in defective[:8]:
        img, _ = load_pair(data, rec["file_name"])
        sheet_imgs.append(draw_annotations(img, by_image[rec["id"]], cats))
        sheet_txt.append(rec["file_name"])
    cv2.imwrite(str(out / "step1_annotations.png"), tile(sheet_imgs, sheet_txt, cols=4, scale=0.75))
    print("Step 1: saved step1_annotations.png (boxes in orange, polygons in green)")

    # Step 2: label quality ----------------------------------------------------
    boxes_a = [by_image[r["id"]][0]["bbox"] for r in defective]
    labels_a = np.array([1 if r["id"] in by_image else 0 for r in images])
    boxes_b, labels_b = simulate_second_annotator(boxes_a, labels_a, rng)
    ious = [box_iou(a, b) for a, b in zip(boxes_a, boxes_b)]
    kappa = cohen_kappa_score(labels_a, labels_b)
    print(f"Step 2: mean box IoU = {np.mean(ious):.2f} (min {np.min(ious):.2f}), "
          f"Cohen's kappa = {kappa:.2f}")
    print("        Rule of thumb: kappa above 0.8 is strong agreement. Low values usually "
          "point to a vague guideline.")

    # Step 3: augmentation gallery --------------------------------------------
    rec = defective[0]
    img, mask = load_pair(data, rec["file_name"])
    gallery, caps = [with_box(img, mask)], ["original"]
    for name, fn in AUGMENTATIONS.items():
        a_img, a_mask = fn(img, mask, rng)
        gallery.append(with_box(a_img, a_mask))
        caps.append(name)
    cv2.imwrite(str(out / "step3_augmentations.png"), tile(gallery, caps, cols=4))
    print("Step 3: saved step3_augmentations.png (boxes are recomputed from the masks)")

    # Step 4: copy-paste -------------------------------------------------------
    pairs = []
    for i in range(4):
        src = defective[int(rng.integers(len(defective)))]
        dst = good[int(rng.integers(len(good)))]
        s_img, s_mask = load_pair(data, src["file_name"])
        d_img, _ = load_pair(data, dst["file_name"])
        new_img, new_mask = copy_paste(s_img, s_mask, d_img, rng)
        pairs.append(with_box(new_img, new_mask))
    cv2.imwrite(str(out / "step4_copy_paste.png"),
                tile(pairs, [f"pasted {i + 1}" for i in range(4)], cols=4, scale=0.75))
    print("Step 4: saved step4_copy_paste.png (new defect samples on clean parts)")

    # Step 5: split FIRST, then augment only the training set -----------------
    stems = [r["file_name"] for r in images]
    y = [1 if r["id"] in by_image else 0 for r in images]
    train_names, test_names = train_test_split(stems, test_size=0.25, stratify=y, random_state=0)
    label_of = dict(zip(stems, y))
    train_good = [n for n in train_names if label_of[n] == 0]
    train_bad = [n for n in train_names if label_of[n] == 1]
    print(f"Step 5: train = {len(train_good)} good + {len(train_bad)} defective; "
          f"test = {len(test_names)} images (never augmented)")

    aug_dir = out / "train_augmented"
    (aug_dir / "images").mkdir(parents=True, exist_ok=True)
    (aug_dir / "masks").mkdir(exist_ok=True)
    for name in train_good + train_bad:           # keep the originals
        img, mask = load_pair(data, name)
        cv2.imwrite(str(aug_dir / "images" / name), img)
        cv2.imwrite(str(aug_dir / "masks" / name), mask)
    n_new = 0
    while len(train_bad) + n_new < len(train_good):
        name = train_bad[n_new % len(train_bad)]
        img, mask = load_pair(data, name)
        a_img, a_mask = random_augment(img, mask, rng)
        if bbox_from_mask(a_mask) is None:        # defect left the frame: skip
            continue
        new_name = f"aug_{n_new:03d}_{name}"
        cv2.imwrite(str(aug_dir / "images" / new_name), a_img)
        cv2.imwrite(str(aug_dir / "masks" / new_name), a_mask)
        n_new += 1
    print(f"        Added {n_new} augmented defect images. "
          f"Train is now {len(train_good)} good + {len(train_bad) + n_new} defective.")
    leaked = [n for n in test_names if (aug_dir / "images" / n).exists()]
    print(f"        Test images found in the training folder: {len(leaked)} (must be 0)")
    print(f"Done. Open the PNG files in {out}")


if __name__ == "__main__":
    main()
