import cv2
import numpy as np


TITLES = ["original", "ground truth", "HSV", "LAB"]


def comparison_panel(original, ground_truth, hsv_mask, lab_mask):
    images = [original, ground_truth, hsv_mask, lab_mask]
    tiles = []

    for index in range(4):
        tile = images[index].copy()

        if len(tile.shape) == 2:
            tile = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)

        cv2.rectangle(tile, (0, 0), (150, 28), (250, 250, 250), -1)
        cv2.putText(tile, TITLES[index], (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (15, 15, 15), 1)
        tiles.append(tile)

    top = np.hstack((tiles[0], tiles[1]))
    bottom = np.hstack((tiles[2], tiles[3]))
    panel = np.vstack((top, bottom))
    return panel


def make_overlay(image, masks, colors):
    overlay = image.copy()
    height = overlay.shape[0]
    width = overlay.shape[1]
    names = ["red", "green", "blue"]

    for name in names:
        mask = masks[name]
        blue = colors[name][0]
        green = colors[name][1]
        red = colors[name][2]

        for y in range(height):
            for x in range(width):
                if mask[y, x] > 0:
                    overlay[y, x, 0] = int(overlay[y, x, 0] * 0.45 + blue * 0.55)
                    overlay[y, x, 1] = int(overlay[y, x, 1] * 0.45 + green * 0.55)
                    overlay[y, x, 2] = int(overlay[y, x, 2] * 0.45 + red * 0.55)

    return overlay
