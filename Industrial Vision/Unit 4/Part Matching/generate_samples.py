import os

import cv2
import numpy as np

INPUT_DIR = "input"
IMAGE_SIZE = 24
CLASS_NAMES = ("plate", "bracket", "gear", "nut", "cross", "slot")
SAMPLES_PER_CLASS = 14
TRAIN_PAIRS = 720
TEST_PAIRS = 180


def draw_template(image, label):
    center = (20, 20)

    if label == 0:
        cv2.rectangle(image, (6, 9), (34, 31), 255, -1)
        points = [(10, 13), (30, 13), (10, 27), (30, 27)]
        for point in points:
            cv2.circle(image, point, 2, 0, -1)
    elif label == 1:
        cv2.rectangle(image, (7, 9), (15, 33), 255, -1)
        cv2.rectangle(image, (7, 26), (33, 33), 255, -1)
    elif label == 2:
        cv2.circle(image, center, 14, 255, -1)
        cv2.circle(image, center, 5, 0, -1)
        for angle in range(0, 360, 60):
            x = int(center[0] + 10 * np.cos(np.deg2rad(angle)))
            y = int(center[1] + 10 * np.sin(np.deg2rad(angle)))
            cv2.circle(image, (x, y), 2, 0, -1)
    elif label == 3:
        corners = np.zeros((3, 2), dtype=np.int32)
        corners[0, 0] = 20
        corners[0, 1] = 4
        corners[1, 0] = 35
        corners[1, 1] = 32
        corners[2, 0] = 5
        corners[2, 1] = 32
        cv2.fillPoly(image, [corners], 255)
        cv2.circle(image, (20, 23), 5, 0, -1)
    elif label == 4:
        cv2.rectangle(image, (15, 5), (25, 35), 255, -1)
        cv2.rectangle(image, (5, 15), (35, 25), 255, -1)
    else:
        cv2.rectangle(image, (5, 11), (35, 29), 255, -1)
        cv2.rectangle(image, (11, 17), (29, 23), 0, -1)

    return image


def render_part(rng, label):
    source = np.zeros((40, 40), dtype=np.uint8)
    draw_template(source, label)

    angle = float(rng.uniform(-35, 35))
    scale = float(rng.uniform(0.82, 1.12))
    matrix = cv2.getRotationMatrix2D((20, 20), angle, scale)
    shift = rng.uniform(-2.5, 2.5, size=2)
    matrix[0, 2] += shift[0]
    matrix[1, 2] += shift[1]
    warped = cv2.warpAffine(source, matrix, (40, 40))
    patch = cv2.resize(warped, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)

    noise = rng.normal(0, 9, (IMAGE_SIZE, IMAGE_SIZE))
    noisy = np.clip(patch.astype(np.float32) + noise, 0, 255)
    return noisy.astype(np.uint8)


def make_pairs(rng, labels, count):
    groups = {}
    for label in range(len(CLASS_NAMES)):
        group = []
        for index in range(len(labels)):
            if labels[index] == label:
                group.append(index)
        groups[label] = group

    left = []
    right = []
    targets = []
    while len(targets) < count:
        is_match = len(targets) % 2 == 0
        first = int(rng.integers(len(labels)))

        if is_match:
            choices = groups[labels[first]]
            second = int(rng.choice(choices))
            if second == first:
                continue
        else:
            second = int(rng.integers(len(labels)))
            if labels[second] == labels[first]:
                continue

        left.append(first)
        right.append(second)
        if is_match:
            targets.append(1)
        else:
            targets.append(0)

    return np.array(left), np.array(right), np.array(targets, dtype=np.int64)


def pair_images(images, left, right):
    pairs = np.zeros((len(left), 2, 1, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    for index in range(len(left)):
        pairs[index, 0, 0] = images[left[index], 0]
        pairs[index, 1, 0] = images[right[index], 0]
    return pairs


def contact_sheet(images, labels, count=12):
    canvas = np.full((144, 432, 3), 255, dtype=np.uint8)

    for index in range(count):
        tile = np.clip(images[index, 0] * 255, 0, 255).astype(np.uint8)
        tile = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)
        tile = cv2.resize(tile, (72, 72), interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(tile, (0, 0), (72, 20), (245, 245, 245), -1)
        cv2.putText(tile, CLASS_NAMES[labels[index]], (3, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (20, 20, 20), 1)
        row = index // 6
        col = index % 6
        top = row * 72
        left = col * 72
        canvas[top:top + 72, left:left + 72] = tile

    return canvas


def main():
    os.makedirs(INPUT_DIR, exist_ok=True)
    rng = np.random.default_rng(42)

    images = []
    labels = []
    for label in range(len(CLASS_NAMES)):
        for item in range(SAMPLES_PER_CLASS):
            images.append(render_part(rng, label))
            labels.append(label)

    data = np.zeros((len(images), 1, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    for index in range(len(images)):
        data[index, 0] = images[index] / 255.0
    targets = np.array(labels, dtype=np.int64)

    np.save(os.path.join(INPUT_DIR, "parts.npy"), data)
    np.save(os.path.join(INPUT_DIR, "part_labels.npy"), targets)
    cv2.imwrite(os.path.join(INPUT_DIR, "part_samples.png"), contact_sheet(data, targets))

    for prefix, count in (("train", TRAIN_PAIRS), ("test", TEST_PAIRS)):
        left, right, pair_targets = make_pairs(rng, targets, count)
        pairs = pair_images(data, left, right)
        np.save(os.path.join(INPUT_DIR, prefix + "_pairs.npy"), pairs)
        np.save(os.path.join(INPUT_DIR, prefix + "_pair_labels.npy"), pair_targets)

    print("Generated {} parts and {} matching pairs in input/".format(
        len(targets), TRAIN_PAIRS + TEST_PAIRS
    ))


if __name__ == "__main__":
    main()
