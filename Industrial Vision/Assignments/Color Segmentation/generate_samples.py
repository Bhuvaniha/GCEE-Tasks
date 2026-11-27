import os

import cv2
import numpy as np


INPUT_DIR = "input"
WIDTH = 640
HEIGHT = 480

REFERENCE_BGR = {
    "red": (0, 0, 215),
    "green": (0, 190, 0),
    "blue": (215, 0, 0),
}


def base_image():
    np.random.seed(7)
    coarse = np.random.randint(155, 205, (24, 32)).astype(np.uint8)
    texture = cv2.resize(coarse, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)
    noise = np.random.normal(0, 3.5, (HEIGHT, WIDTH))

    gray = texture.astype(np.float32) + noise

    for y in range(HEIGHT):
        for x in range(WIDTH):
            value = int(gray[y, x])
            if value < 0:
                value = 0
            if value > 255:
                value = 255
            gray[y, x] = value

    gray = gray.astype(np.uint8)
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return image


def shade(image, color, mask):
    result = image.copy()

    for y in range(HEIGHT):
        amount = 0.09 * y / (HEIGHT - 1)
        blue = int(color[0] * (1.0 - amount) + 255 * amount)
        green = int(color[1] * (1.0 - amount) + 255 * amount)
        red = int(color[2] * (1.0 - amount) + 255 * amount)

        for x in range(WIDTH):
            if mask[y, x] > 0:
                result[y, x, 0] = blue
                result[y, x, 1] = green
                result[y, x, 2] = red

    return result


def shape_masks():
    masks = {}

    red = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    cv2.rectangle(red, (70, 75), (270, 225), 255, -1)
    cv2.rectangle(red, (95, 100), (245, 200), 0, -1)
    masks["red"] = red

    green = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    cv2.circle(green, (455, 165), 86, 255, -1)
    cv2.circle(green, (455, 165), 34, 0, -1)
    masks["green"] = green

    blue = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    corners = np.array([[325, 285], [495, 285], [410, 420]], dtype=np.int32)
    cv2.fillPoly(blue, [corners], 255)
    cv2.circle(blue, (410, 335), 24, 0, -1)
    masks["blue"] = blue

    return masks


def main():
    os.makedirs(INPUT_DIR, exist_ok=True)

    image = base_image()
    masks = shape_masks()
    names = ["red", "green", "blue"]

    for name in names:
        mask = masks[name]
        image = shade(image, REFERENCE_BGR[name], mask)
        path = os.path.join(INPUT_DIR, "mask_" + name + ".png")
        cv2.imwrite(path, mask)

    scene_path = os.path.join(INPUT_DIR, "scene.png")
    cv2.imwrite(scene_path, image)
    print("Generated input/scene.png and three ground-truth masks")


if __name__ == "__main__":
    main()
