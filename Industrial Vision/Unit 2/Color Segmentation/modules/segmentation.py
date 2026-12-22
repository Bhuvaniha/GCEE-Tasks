import math

import cv2
import numpy as np


HSV_RANGES = {
    "red": [((0, 110, 70), (12, 255, 255)), ((168, 110, 70), (179, 255, 255))],
    "green": [((42, 90, 70), (78, 255, 255))],
    "blue": [((102, 90, 70), (138, 255, 255))],
}


def hsv_range_mask(hsv, ranges):
    height = hsv.shape[0]
    width = hsv.shape[1]
    mask = np.zeros((height, width), dtype=np.uint8)

    for index in range(len(ranges)):
        lower = np.array(ranges[index][0], dtype=np.uint8)
        upper = np.array(ranges[index][1], dtype=np.uint8)
        part = cv2.inRange(hsv, lower, upper)
        mask = cv2.bitwise_or(mask, part)

    return mask


def lab_distance_mask(lab, target, max_distance=48):
    height = lab.shape[0]
    width = lab.shape[1]
    mask = np.zeros((height, width), dtype=np.uint8)

    for y in range(height):
        for x in range(width):
            d1 = float(lab[y, x, 0]) - float(target[0])
            d2 = float(lab[y, x, 1]) - float(target[1])
            d3 = float(lab[y, x, 2]) - float(target[2])
            distance = math.sqrt(d1 * d1 + d2 * d2 + d3 * d3)

            if distance <= max_distance:
                mask[y, x] = 255

    return mask


def clean_mask(mask):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    return closed


def evaluate_mask(prediction, ground_truth):
    height = prediction.shape[0]
    width = prediction.shape[1]

    intersection = 0
    union = 0
    false_positive = 0
    false_negative = 0

    for y in range(height):
        for x in range(width):
            predicted = prediction[y, x] > 0
            expected = ground_truth[y, x] > 0

            if predicted and expected:
                intersection = intersection + 1
            if predicted or expected:
                union = union + 1
            if predicted and not expected:
                false_positive = false_positive + 1
            if expected and not predicted:
                false_negative = false_negative + 1

    precision = 0.0
    recall = 0.0
    f1 = 0.0
    iou = 0.0

    if intersection + false_positive > 0:
        precision = intersection / (intersection + false_positive)
    if intersection + false_negative > 0:
        recall = intersection / (intersection + false_negative)
    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    if union > 0:
        iou = intersection / union

    result = {
        "intersection": intersection,
        "union": union,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
    }
    return result
