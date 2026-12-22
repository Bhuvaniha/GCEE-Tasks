"""
01_classical_denoising_opencv.py
================================
Classical Image Denoising Tutorial using OpenCV.
Compares Gaussian, Median, Bilateral, and Non-Local Means (NLM) filters
on Gaussian noise and Salt-and-Pepper noise using PSNR and SSIM metrics.

Requirements:
    pip install opencv-python numpy matplotlib scikit-image
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim


def evaluate(clean_rgb: np.ndarray, test_rgb: np.ndarray, label: str) -> tuple:
    """Compute and print PSNR (dB) and SSIM."""
    p = psnr(clean_rgb, test_rgb, data_range=255)
    s = ssim(clean_rgb, test_rgb, channel_axis=2, data_range=255)
    print(f"{label:<32} | PSNR: {p:6.2f} dB | SSIM: {s:.4f}")
    return p, s


def main():
    # 1. Load sample images (BGR -> RGB)
    clean = cv2.cvtColor(cv2.imread("sample_clean_hr.png"), cv2.COLOR_BGR2RGB)
    noisy_gauss = cv2.cvtColor(cv2.imread("sample_noisy_gaussian.png"), cv2.COLOR_BGR2RGB)
    noisy_sp = cv2.cvtColor(cv2.imread("sample_noisy_salt_pepper.png"), cv2.COLOR_BGR2RGB)

    print("=== Experiment A: Additive Gaussian Noise (sigma=25) ===")
    evaluate(clean, noisy_gauss, "Noisy Input (Gaussian)")

    gauss_blur = cv2.GaussianBlur(noisy_gauss, (5, 5), sigmaX=1.2)
    evaluate(clean, gauss_blur, "Gaussian Filter (5x5)")

    bilateral = cv2.bilateralFilter(noisy_gauss, d=9, sigmaColor=75, sigmaSpace=75)
    evaluate(clean, bilateral, "Bilateral Filter (Edge-Preserving)")

    nlm = cv2.fastNlMeansDenoisingColored(noisy_gauss, None, h=12, hColor=12,
                                          templateWindowSize=7, searchWindowSize=21)
    evaluate(clean, nlm, "Non-Local Means (NLM)")

    print("\n=== Experiment B: Salt-and-Pepper Impulse Noise (5%) ===")
    evaluate(clean, noisy_sp, "Noisy Input (Salt & Pepper)")

    sp_gauss = cv2.GaussianBlur(noisy_sp, (5, 5), sigmaX=1.2)
    evaluate(clean, sp_gauss, "Gaussian Filter on S&P")

    sp_median = cv2.medianBlur(noisy_sp, ksize=3)
    evaluate(clean, sp_median, "Median Filter (3x3) on S&P")

    # 2. Save side-by-side comparison figure
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    panels = [
        (clean, "Ground Truth (Clean)"),
        (noisy_gauss, "Gaussian Noise"),
        (bilateral, "Bilateral Filter"),
        (nlm, "Non-Local Means (NLM)"),
        (clean, "Ground Truth (Clean)"),
        (noisy_sp, "Salt & Pepper Noise"),
        (sp_gauss, "Gaussian Filter (Blurry)"),
        (sp_median, "Median Filter (Clean)"),
    ]
    for ax, (im, title) in zip(axes.flat, panels):
        ax.imshow(im)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig("output_classical_denoising.png", dpi=150)
    print("\nSaved visual comparison to: output_classical_denoising.png")


if __name__ == "__main__":
    main()
