import os

import cv2

import generate_samples
from modules.detection import clean_response, evaluate, filter_components
from modules.enhancement import black_hat, denoise, local_contrast, otsu_threshold, to_gray
from modules.visualization import error_map, overlay

INPUT_DIR = "input"
OUTPUT_DIR = "output"


def load_images():
    image_path = os.path.join(INPUT_DIR, "concrete.png")
    truth_path = os.path.join(INPUT_DIR, "crack_mask.png")
    if not os.path.exists(image_path) or not os.path.exists(truth_path):
        generate_samples.main()
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    truth = cv2.imread(truth_path, cv2.IMREAD_GRAYSCALE)
    return image, truth


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    image, truth = load_images()

    gray = to_gray(image)
    contrast = local_contrast(gray)
    smooth = denoise(contrast)
    response = black_hat(smooth)
    binary = otsu_threshold(response)
    cleaned = clean_response(binary)
    prediction, count = filter_components(cleaned)

    scores = evaluate(prediction, truth)
    print("components:", count)
    print("precision:", round(scores["precision"], 3))
    print("recall:", round(scores["recall"], 3))
    print("f1:", round(scores["f1"], 3))

    cv2.imwrite(os.path.join(OUTPUT_DIR, "gray.png"), gray)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "contrast.png"), contrast)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "denoised.png"), smooth)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "response.png"), response)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "binary.png"), binary)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "cleaned.png"), cleaned)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "detected_cracks.png"), prediction)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "overlay.png"), overlay(image, prediction))
    cv2.imwrite(os.path.join(OUTPUT_DIR, "errors.png"), error_map(image, truth, prediction))

    with open(os.path.join(OUTPUT_DIR, "metrics.txt"), "w") as file:
        file.write("components: " + str(count) + "\n")
        for key, value in scores.items():
            file.write(str(key) + ": " + str(value) + "\n")


if __name__ == "__main__":
    main()
