import cv2


def to_gray(image):
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def local_contrast(gray):
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    return clahe.apply(gray)


def denoise(gray):
    return cv2.bilateralFilter(gray, 9, 35, 35)


def black_hat(gray):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    return cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)


def otsu_threshold(image):
    _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary
