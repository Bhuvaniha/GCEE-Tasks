import os

import cv2

import generate_samples
from modules.feature_detection import detect_orb, detect_sift
from modules.matching import count_inliers, estimate_pose, match_descriptors, project_corners
from modules.visualization import draw_detection, draw_matches

INPUT_DIR = "input"
OUTPUT_DIR = "output"
SCENE_NAME = "scene.png"
PART_A_FILE = "part_a.png"
PART_B_FILE = "part_b.png"
PART_A_LABEL = "Part_A"
PART_B_LABEL = "Part_B"
METHOD_SIFT = "SIFT"
METHOD_ORB = "ORB"
MIN_INLIERS = 10


def load_images():
    names = [SCENE_NAME, PART_A_FILE, PART_B_FILE]
    paths = []

    for name in names:
        path = os.path.join(INPUT_DIR, name)
        paths.append(path)

    missing = []
    for path in paths:
        if not os.path.isfile(path):
            missing.append(path)

    if len(missing) > 0:
        generate_samples.main()

    images = {}
    for name in names:
        path = os.path.join(INPUT_DIR, name)
        images[name] = cv2.imread(path)

    bad = []
    for name in names:
        if images[name] is None:
            bad.append(name)

    if len(bad) > 0:
        message = "Could not read: "
        for name in bad:
            message = message + name + " "
        raise FileNotFoundError(message)

    return images


def get_label(file_name):
    if file_name == PART_A_FILE:
        return PART_A_LABEL
    return PART_B_LABEL


def get_color(file_name):
    if file_name == PART_A_FILE:
        return (0, 0, 255)
    return (0, 200, 0)


def make_match_file_name(method, file_name):
    part_name = file_name.replace(".png", "")
    return method.lower() + "_" + part_name + "_matches.png"


def run_method(method, detector, images):
    scene = images[SCENE_NAME]
    scene_keypoints, scene_descriptors = detector(scene)
    annotated = scene.copy()
    found = []

    print("")
    print(method + ": " + str(len(scene_keypoints)) + " scene keypoints")

    file_names = [PART_A_FILE, PART_B_FILE]

    for file_name in file_names:
        reference = images[file_name]
        reference_keypoints, reference_descriptors = detector(reference)
        matches = match_descriptors(reference_descriptors, scene_descriptors, method)

        matches_file = make_match_file_name(method, file_name)
        matches_path = os.path.join(OUTPUT_DIR, matches_file)
        preview = draw_matches(reference, reference_keypoints, scene, scene_keypoints, matches)
        cv2.imwrite(matches_path, preview)

        inliers = 0
        homography = None
        pose = estimate_pose(reference_keypoints, scene_keypoints, matches)

        if pose is not None:
            homography = pose[0]
            inlier_mask = pose[1]
            inliers = count_inliers(inlier_mask)

        print("  " + file_name + ": " + str(len(reference_keypoints)) + " keypoints, "
              + str(len(matches)) + " good matches, " + str(inliers) + " inliers")

        if inliers >= MIN_INLIERS:
            label = get_label(file_name)
            color = get_color(file_name)
            corners = project_corners(reference, homography)
            annotated = draw_detection(annotated, corners, label, color)
            found.append([label, inliers])

    scene_file = method.lower() + "_identified_scene.png"
    scene_path = os.path.join(OUTPUT_DIR, scene_file)
    cv2.imwrite(scene_path, annotated)

    if len(found) == 0:
        print("  no part identified")
        return

    best = found[0]
    for item in found:
        if item[1] > best[1]:
            best = item

    print("  identified: " + best[0] + " (" + str(best[1]) + " inliers)")


def main():
    if not os.path.isdir(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    images = load_images()

    detectors = []
    detectors.append([METHOD_SIFT, detect_sift])
    detectors.append([METHOD_ORB, detect_orb])

    for item in detectors:
        method = item[0]
        detector = item[1]
        run_method(method, detector, images)

if __name__ == "__main__":
    main()
