import cv2
import numpy as np


def line_chart(values, label, size=(560, 300)):
    width, height = size
    canvas = np.full((height, width, 3), 250, dtype=np.uint8)

    low = 0.0
    high = 0.0
    for value in values:
        if float(value) < low:
            low = float(value)
        if float(value) > high:
            high = float(value)
    if high == low:
        high = low + 1.0

    left = 50
    right = width - 15
    top = 15
    bottom = height - 35

    for tick in range(5):
        y = int(bottom - (bottom - top) * tick / 4)
        cv2.line(canvas, (left, y), (right, y), (215, 215, 215), 1)
        value = low + (high - low) * tick / 4
        cv2.putText(canvas, "{:.2f}".format(value), (5, y + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (70, 70, 70), 1)

    points = []
    for index in range(len(values)):
        x = left + int((right - left) * index / max(len(values) - 1, 1))
        y = bottom - int((bottom - top) * (float(values[index]) - low) / (high - low))
        points.append((x, y))

    for index in range(len(points) - 1):
        cv2.line(canvas, points[index], points[index + 1], (40, 40, 200), 2)

    cv2.putText(canvas, label, (left + 10, height - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 200), 1)
    return canvas


def distance_histogram(positive, negative, size=(640, 320)):
    width, height = size
    canvas = np.full((height, width, 3), 250, dtype=np.uint8)

    low = float(positive[0])
    high = float(positive[0])
    for value in positive:
        if float(value) < low:
            low = float(value)
        if float(value) > high:
            high = float(value)
    for value in negative:
        if float(value) < low:
            low = float(value)
        if float(value) > high:
            high = float(value)
    if high == low:
        high = low + 1.0

    bins = 24
    counts_positive = np.zeros(bins, dtype=np.int32)
    counts_negative = np.zeros(bins, dtype=np.int32)
    for value in positive:
        index = int((float(value) - low) / (high - low) * bins)
        index = min(index, bins - 1)
        counts_positive[index] += 1
    for value in negative:
        index = int((float(value) - low) / (high - low) * bins)
        index = min(index, bins - 1)
        counts_negative[index] += 1

    maximum = 1
    for index in range(bins):
        if counts_positive[index] > maximum:
            maximum = counts_positive[index]
        if counts_negative[index] > maximum:
            maximum = counts_negative[index]

    left = 45
    right = width - 15
    top = 20
    bottom = height - 45
    bar_width = (right - left) // bins

    for index in range(bins):
        x = left + index * bar_width
        height_positive = int((bottom - top) * counts_positive[index] / maximum)
        height_negative = int((bottom - top) * counts_negative[index] / maximum)
        cv2.rectangle(canvas, (x, bottom - height_positive),
                      (x + bar_width // 2 - 1, bottom), (40, 170, 40), -1)
        cv2.rectangle(canvas, (x + bar_width // 2, bottom - height_negative),
                      (x + bar_width - 1, bottom), (40, 40, 200), -1)

    for index in range(5):
        x = left + int((right - left) * index / 4)
        value = low + (high - low) * index / 4
        cv2.putText(canvas, "{:.1f}".format(value), (x - 12, bottom + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (70, 70, 70), 1)

    cv2.putText(canvas, "green = same part   blue = different part", (left, 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 30, 30), 1)
    return canvas


def pair_sheet(pairs, targets, distances, threshold, count=12):
    number = min(count, len(pairs))
    rows = (number + 3) // 4
    canvas = np.full((rows * 110, 760, 3), 255, dtype=np.uint8)

    for index in range(number):
        tile = np.zeros((110, 190, 3), dtype=np.uint8)
        for side in range(2):
            patch = np.clip(pairs[index, side, 0] * 255, 0, 255).astype(np.uint8)
            patch = cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR)
            patch = cv2.resize(patch, (88, 88), interpolation=cv2.INTER_NEAREST)
            tile[18:106, 4 + side * 96:92 + side * 96] = patch

        predicted = distances[index] <= threshold
        if predicted == (targets[index] == 1):
            color = (40, 170, 40)
        else:
            color = (40, 40, 210)
        if targets[index] == 1:
            title = "match"
        else:
            title = "different"
        cv2.rectangle(tile, (0, 0), (190, 18), color, -1)
        cv2.putText(tile, "{}  d={:.2f}".format(title, distances[index]), (5, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)

        row = index // 4
        col = index % 4
        top = row * 110
        left = col * 190
        canvas[top:top + 110, left:left + 190] = tile

    return canvas
