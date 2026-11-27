import cv2
import numpy as np


def clean_response(binary):
    small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, small)
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, large)


def filter_components(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    filtered = np.zeros_like(mask)
    kept = 0
    for index in range(1, count):
        if stats[index, 4] > 14:
            filtered[labels == index] = 255
            kept += 1
    return filtered, kept


def evaluate(prediction, truth):
    predicted = prediction > 0
    expected = truth > 0
    true_positive = np.count_nonzero(predicted & expected)
    false_positive = np.count_nonzero(predicted & ~expected)
    false_negative = np.count_nonzero(~predicted & expected)
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    f1 = 2 * precision * recall / max(precision + recall, 0.0001)
    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
