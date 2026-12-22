import os

import cv2
import numpy as np

INPUT_DIR = "input"
BACKGROUND = (235, 235, 235)


def blank(width, height):
    image = np.full((height, width, 3), BACKGROUND, dtype=np.uint8)
    return image


def make_part_a():
    image = blank(320, 240)

    cv2.rectangle(image, (30, 35), (290, 200), (70, 110, 160), -1)
    cv2.rectangle(image, (50, 55), (270, 180), (110, 150, 200), -1)
    cv2.circle(image, (160, 118), 34, BACKGROUND, -1)
    cv2.circle(image, (160, 118), 34, (40, 60, 90), 3)
    cv2.circle(image, (75, 118), 10, BACKGROUND, -1)
    cv2.circle(image, (245, 118), 10, BACKGROUND, -1)
    cv2.rectangle(image, (140, 28), (180, 55), (70, 110, 160), -1)
    cv2.line(image, (60, 66), (260, 66), (55, 85, 125), 3)
    cv2.line(image, (60, 170), (260, 170), (55, 85, 125), 3)
    cv2.putText(image, "A12", (128, 138), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (35, 55, 85), 2)

    return image


def make_part_b():
    image = blank(320, 240)

    corners = np.int32([
        [160, 25],
        [272, 80],
        [272, 165],
        [160, 215],
        [48, 165],
        [48, 80]
    ])

    cv2.fillPoly(image, [corners], (160, 100, 70))
    cv2.polylines(image, [corners], True, (95, 55, 35), 3)
    cv2.rectangle(image, (105, 85), (215, 150), BACKGROUND, -1)
    cv2.rectangle(image, (122, 100), (198, 135), (120, 70, 50), -1)
    cv2.circle(image, (160, 52), 9, BACKGROUND, -1)
    cv2.circle(image, (160, 188), 9, BACKGROUND, -1)
    cv2.circle(image, (78, 125), 9, BACKGROUND, -1)
    cv2.circle(image, (242, 125), 9, BACKGROUND, -1)
    cv2.putText(image, "B7", (134, 128), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (210, 210, 210), 2)

    return image


def paste_rotated(scene, part, center, angle, scale):
    height = part.shape[0]
    width = part.shape[1]
    middle = (width / 2, height / 2)

    matrix = cv2.getRotationMatrix2D(middle, angle, scale)
    rotated = cv2.warpAffine(part, matrix, (width, height), borderValue=BACKGROUND)

    mask = np.zeros((height, width), dtype=np.uint8)

    for y in range(height):
        for x in range(width):
            pixel = rotated[y, x]
            if pixel[0] != BACKGROUND[0] or pixel[1] != BACKGROUND[1] or pixel[2] != BACKGROUND[2]:
                mask[y, x] = 255

    rotated_height = rotated.shape[0]
    rotated_width = rotated.shape[1]
    left = center[0] - rotated_width // 2
    top = center[1] - rotated_height // 2
    region = scene[top:top + rotated_height, left:left + rotated_width]

    for y in range(rotated_height):
        for x in range(rotated_width):
            if mask[y, x] > 0:
                region[y, x] = rotated[y, x]


def make_scene(part_a, part_b):
    scene = blank(900, 650)

    cv2.rectangle(scene, (40, 560), (860, 610), (205, 205, 205), -1)
    cv2.circle(scene, (820, 70), 38, (220, 210, 190), -1)
    paste_rotated(scene, part_a, (235, 220), 18, 0.85)
    paste_rotated(scene, part_b, (655, 400), -22, 0.8)

    return scene


def main():
    if not os.path.isdir(INPUT_DIR):
        os.makedirs(INPUT_DIR)

    part_a = make_part_a()
    part_b = make_part_b()
    scene = make_scene(part_a, part_b)

    cv2.imwrite(os.path.join(INPUT_DIR, "part_a.png"), part_a)
    cv2.imwrite(os.path.join(INPUT_DIR, "part_b.png"), part_b)
    cv2.imwrite(os.path.join(INPUT_DIR, "scene.png"), scene)

    print("Generated sample images in input/")


if __name__ == "__main__":
    main()
