import cv2
import numpy as np


def hsv_from_bgr(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return hsv


def lab_from_bgr(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    return lab


def rgb_channels(image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return rgb


def channel_grid(channels, labels, cell_size=(240, 90)):
    width = cell_size[0]
    height = cell_size[1]
    tiles = []

    for index in range(3):
        channel = channels[index]
        label = labels[index]

        tile = cv2.resize(channel, (width, height), interpolation=cv2.INTER_AREA)

        if len(tile.shape) == 2:
            tile = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)

        cv2.rectangle(tile, (0, 0), (width, 26), (245, 245, 245), -1)
        cv2.putText(tile, label, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1)
        tiles.append(tile)

    row = np.hstack((tiles[0], tiles[1], tiles[2]))
    return row


def lab_target(bgr_color):
    sample = np.zeros((1, 1, 3), dtype=np.uint8)
    sample[0, 0, 0] = bgr_color[0]
    sample[0, 0, 1] = bgr_color[1]
    sample[0, 0, 2] = bgr_color[2]

    lab = lab_from_bgr(sample)
    target = np.zeros(3, dtype=np.float32)
    target[0] = lab[0, 0, 0]
    target[1] = lab[0, 0, 1]
    target[2] = lab[0, 0, 2]
    return target
