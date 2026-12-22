import csv
import os

import cv2

import generate_samples
from modules.color_spaces import channel_grid
from modules.color_spaces import hsv_from_bgr
from modules.color_spaces import lab_from_bgr
from modules.color_spaces import lab_target
from modules.color_spaces import rgb_channels
from modules.segmentation import HSV_RANGES
from modules.segmentation import clean_mask
from modules.segmentation import evaluate_mask
from modules.segmentation import hsv_range_mask
from modules.segmentation import lab_distance_mask
from modules.visualization import comparison_panel
from modules.visualization import make_overlay


INPUT_DIR = "input"
OUTPUT_DIR = "output"
SCENE_NAME = "scene.png"

COLORS = {
    "red": (0, 0, 255),
    "green": (0, 200, 0),
    "blue": (255, 0, 0),
}


def load_scene():
    path = os.path.join(INPUT_DIR, SCENE_NAME)

    if os.path.isfile(path) == False:
        generate_samples.main()

    image = cv2.imread(path)

    if image is None:
        raise FileNotFoundError("Could not read " + path)

    return image


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    image = load_scene()
    hsv = hsv_from_bgr(image)
    lab = lab_from_bgr(image)
    rgb = rgb_channels(image)

    red_channel, green_channel, blue_channel = cv2.split(rgb)
    hue_channel, saturation_channel, value_channel = cv2.split(hsv)
    light_channel, a_channel, b_channel = cv2.split(lab)

    rgb_grid = channel_grid([red_channel, green_channel, blue_channel], ["R", "G", "B"])
    hsv_grid = channel_grid([hue_channel, saturation_channel, value_channel], ["H", "S", "V"])
    lab_grid = channel_grid([light_channel, a_channel, b_channel], ["L", "a", "b"])

    cv2.imwrite(os.path.join(OUTPUT_DIR, "rgb_channels.png"), rgb_grid)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "hsv_channels.png"), hsv_grid)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "lab_channels.png"), lab_grid)

    names = ["red", "green", "blue"]
    hsv_masks = {}
    lab_masks = {}
    overlays = {}
    rows = []

    for name in names:
        truth_path = os.path.join(INPUT_DIR, "mask_" + name + ".png")
        truth = cv2.imread(truth_path, cv2.IMREAD_GRAYSCALE)

        if truth is None:
            raise FileNotFoundError("Could not read " + truth_path)

        raw_hsv = hsv_range_mask(hsv, HSV_RANGES[name])
        target = lab_target(generate_samples.REFERENCE_BGR[name])
        raw_lab = lab_distance_mask(lab, target)

        hsv_mask = clean_mask(raw_hsv)
        lab_mask = clean_mask(raw_lab)

        hsv_masks[name] = hsv_mask
        lab_masks[name] = lab_mask

        hsv_path = os.path.join(OUTPUT_DIR, name + "_hsv_mask.png")
        lab_path = os.path.join(OUTPUT_DIR, name + "_lab_mask.png")
        comparison_path = os.path.join(OUTPUT_DIR, name + "_comparison.png")
        panel = comparison_panel(image, truth, hsv_mask, lab_mask)

        cv2.imwrite(hsv_path, hsv_mask)
        cv2.imwrite(lab_path, lab_mask)
        cv2.imwrite(comparison_path, panel)

        hsv_score = evaluate_mask(hsv_mask, truth)
        lab_score = evaluate_mask(lab_mask, truth)

        print(name + ": HSV IoU=" + format(hsv_score["iou"], ".3f") +
              " F1=" + format(hsv_score["f1"], ".3f") +
              " | LAB IoU=" + format(lab_score["iou"], ".3f") +
              " F1=" + format(lab_score["f1"], ".3f"))

        rows.append([name, "HSV", hsv_score["precision"], hsv_score["recall"],
                     hsv_score["f1"], hsv_score["iou"]])
        rows.append([name, "LAB", lab_score["precision"], lab_score["recall"],
                     lab_score["f1"], lab_score["iou"]])

    for name in names:
        overlays[name] = cv2.bitwise_or(hsv_masks[name], lab_masks[name])

    final = make_overlay(image, overlays, COLORS)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "segmented_scene.png"), final)

    csv_path = os.path.join(OUTPUT_DIR, "metrics.csv")
    handle = open(csv_path, "w", newline="")
    writer = csv.writer(handle)
    writer.writerow(["color", "space", "precision", "recall", "f1", "iou"])

    for row in rows:
        values = [row[0], row[1]]
        for index in range(2, 6):
            values.append(format(row[index], ".4f"))
        writer.writerow(values)

    handle.close()

if __name__ == "__main__":
    main()
