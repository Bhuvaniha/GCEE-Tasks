import cv2


def overlay(image, prediction):
    result = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    result[prediction > 0] = (40, 40, 220)
    return result


def error_map(image, truth, prediction):
    result = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    result[(prediction > 0) & (truth == 0)] = (40, 40, 230)
    result[(prediction == 0) & (truth > 0)] = (40, 220, 40)
    return result
