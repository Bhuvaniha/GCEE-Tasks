import cv2

from modules.visualization import to_gray


def detect_sift(image, nfeatures=1200):
    detector = cv2.SIFT_create(nfeatures=nfeatures)
    gray = to_gray(image)
    keypoints, descriptors = detector.detectAndCompute(gray, None)
    return keypoints, descriptors


def detect_orb(image, nfeatures=2000):
    detector = cv2.ORB_create(nfeatures=nfeatures)
    gray = to_gray(image)
    keypoints, descriptors = detector.detectAndCompute(gray, None)
    return keypoints, descriptors
