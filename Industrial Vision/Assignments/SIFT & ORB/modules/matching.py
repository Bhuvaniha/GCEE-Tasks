import cv2
import numpy as np


def match_descriptors(reference_descriptors, scene_descriptors, method, ratio=0.78):
    if reference_descriptors is None:
        return []
    if scene_descriptors is None:
        return []

    norm = cv2.NORM_L2
    if method == "ORB":
        norm = cv2.NORM_HAMMING

    matcher = cv2.BFMatcher(norm)
    pairs = matcher.knnMatch(reference_descriptors, scene_descriptors, k=2)

    good = []
    for pair in pairs:
        first = pair[0]
        second = pair[1]
        if first.distance < ratio * second.distance:
            good.append(first)

    return good


def estimate_pose(reference_keypoints, scene_keypoints, matches):
    if len(matches) < 4:
        return None

    source = []
    target = []

    for match in matches:
        source_point = reference_keypoints[match.queryIdx].pt
        target_point = scene_keypoints[match.trainIdx].pt
        source.append(source_point)
        target.append(target_point)

    source_points = np.float32(source)
    target_points = np.float32(target)

    homography, mask = cv2.findHomography(source_points, target_points, cv2.RANSAC, 5.0)

    if homography is None:
        return None
    if mask is None:
        return None

    inliers = []
    for value in mask.ravel():
        if value > 0:
            inliers.append(True)
        else:
            inliers.append(False)

    return homography, inliers


def count_inliers(inliers):
    total = 0
    for value in inliers:
        if value:
            total = total + 1
    return total


def project_corners(image, homography):
    height = image.shape[0]
    width = image.shape[1]

    corners = np.float32([
        [0, 0],
        [width, 0],
        [width, height],
        [0, height]
    ])

    shaped_corners = corners.reshape(-1, 1, 2)
    transformed = cv2.perspectiveTransform(shaped_corners, homography)

    result = []
    for point in transformed.reshape(-1, 2):
        x = int(point[0])
        y = int(point[1])
        result.append([x, y])

    return np.int32(result)
