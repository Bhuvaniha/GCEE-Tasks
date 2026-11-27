import os

import cv2
import numpy as np

INPUT_DIR = "input"
SIZE = 600


def concrete_texture():
    coarse = np.random.randint(120, 200, (30, 30)).astype(float)
    medium = np.random.randint(145, 185, (120, 120)).astype(float)
    base = cv2.resize(coarse, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    detail = cv2.resize(medium, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    texture = 0.65 * base + 0.35 * detail
    texture = texture + np.random.normal(0, 5, (SIZE, SIZE))
    return np.clip(texture, 0, 255).astype(np.uint8)


def jagged_path(start, steps, angle):
    points = [start]
    x = float(start[0])
    y = float(start[1])
    for _ in range(steps):
        angle = angle + np.random.normal(0, 0.28)
        x = x + np.cos(angle) * np.random.uniform(5, 11)
        y = y + np.sin(angle) * np.random.uniform(5, 11)
        x = int(np.clip(x, 12, SIZE - 13))
        y = int(np.clip(y, 12, SIZE - 13))
        points.append((x, y))
    return np.array(points, dtype=np.int32)


def crack_mask():
    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    for _ in range(6):
        start = (np.random.randint(40, SIZE - 40), np.random.randint(40, SIZE - 40))
        steps = np.random.randint(14, 27)
        angle = np.random.uniform(0, 2 * np.pi)
        path = jagged_path(start, steps, angle)
        thickness = np.random.randint(2, 5)
        cv2.polylines(mask, [path], False, 255, thickness)

        branch_start = path[np.random.randint(4, len(path) - 2)]
        branch_angle = np.random.uniform(0, 2 * np.pi)
        branch = jagged_path(branch_start, np.random.randint(5, 12), branch_angle)
        cv2.polylines(mask, [branch], False, 255, max(1, thickness - 1))
    return mask


def apply_cracks(image, mask):
    soft = cv2.GaussianBlur(mask, (3, 3), 0).astype(float) / 255
    result = image.astype(float) * (1 - 0.78 * soft)
    for _ in range(60):
        x = np.random.randint(10, SIZE - 10)
        y = np.random.randint(10, SIZE - 10)
        radius = np.random.randint(1, 4)
        color = float(np.random.uniform(-45, -18))
        cv2.circle(result, (x, y), radius, color, -1)
    for _ in range(14):
        x = np.random.randint(60, SIZE - 60)
        y = np.random.randint(60, SIZE - 60)
        radius = np.random.randint(18, 42)
        color = float(np.random.uniform(-16, -6))
        cv2.circle(result, (x, y), radius, color, -1)
    result = result + np.random.normal(0, 3.5, (SIZE, SIZE))
    return np.clip(result, 0, 255).astype(np.uint8)


def main():
    np.random.seed(9)
    os.makedirs(INPUT_DIR, exist_ok=True)
    texture = concrete_texture()
    truth = crack_mask()
    image = apply_cracks(texture, truth)
    cv2.imwrite(os.path.join(INPUT_DIR, "concrete.png"), image)
    cv2.imwrite(os.path.join(INPUT_DIR, "crack_mask.png"), truth)
    print("Generated input/concrete.png and input/crack_mask.png")


if __name__ == "__main__":
    main()
