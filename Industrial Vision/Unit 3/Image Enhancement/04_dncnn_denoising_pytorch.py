"""
04_dncnn_denoising_pytorch.py
=============================
DnCNN (Denoising Convolutional Neural Network) Tutorial in PyTorch.
Demonstrates Residual Learning: the network predicts the noise map (v)
and subtracts it from the noisy input (y) to recover the clean image (x = y - v).

Requirements:
    pip install torch numpy pillow matplotlib scikit-image
"""

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim


class DnCNN(nn.Module):
    """Residual-Learning Denoising CNN (Zhang et al., 2017)."""

    def __init__(self, channels: int = 3, num_layers: int = 7, features: int = 64):
        super().__init__()
        layers = [
            nn.Conv2d(channels, features, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
        ]
        for _ in range(num_layers - 2):
            layers += [
                nn.Conv2d(features, features, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(features),
                nn.ReLU(inplace=True),
            ]
        layers.append(nn.Conv2d(features, channels, kernel_size=3, padding=1, bias=False))
        self.dncnn = nn.Sequential(*layers)

    def forward(self, noisy_x: torch.Tensor) -> torch.Tensor:
        # Predict residual noise map and subtract from noisy input
        predicted_noise = self.dncnn(noisy_x)
        return noisy_x - predicted_noise


def to_tensor(img_np: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(img_np.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)


def to_numpy(tensor: torch.Tensor) -> np.ndarray:
    arr = tensor.squeeze(0).detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    return (arr * 255.0).round().astype(np.uint8)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running DnCNN residual denoising demo on: {device}")

    clean_np = np.array(Image.open("sample_clean_hr.png").convert("RGB"))
    noisy_np = np.array(Image.open("sample_noisy_gaussian.png").convert("RGB"))

    noisy_psnr = psnr(clean_np, noisy_np, data_range=255)
    noisy_ssim = ssim(clean_np, noisy_np, channel_axis=2, data_range=255)
    print(f"Noisy Input  | PSNR: {noisy_psnr:.2f} dB | SSIM: {noisy_ssim:.4f}")

    # Lightweight 7-layer DnCNN for fast classroom demo (full paper uses 17 layers)
    model = DnCNN(channels=3, num_layers=7, features=48).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    x_noisy = to_tensor(noisy_np).to(device)
    y_clean = to_tensor(clean_np).to(device)

    epochs = 40
    model.train()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        denoised = model(x_noisy)
        loss = criterion(denoised, y_clean)
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch [{epoch:02d}/{epochs}] | MSE Loss: {loss.item():.6f}")

    model.eval()
    with torch.no_grad():
        denoised_np = to_numpy(model(x_noisy))

    dn_psnr = psnr(clean_np, denoised_np, data_range=255)
    dn_ssim = ssim(clean_np, denoised_np, channel_axis=2, data_range=255)
    print(f"DnCNN Output | PSNR: {dn_psnr:.2f} dB | SSIM: {dn_ssim:.4f}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, im, title in zip(
        axes,
        [noisy_np, denoised_np, clean_np],
        [
            f"Noisy Input\nPSNR: {noisy_psnr:.2f} dB",
            f"DnCNN Denoised\nPSNR: {dn_psnr:.2f} dB",
            "Ground Truth (Clean)",
        ],
    ):
        ax.imshow(im)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig("output_dncnn_comparison.png", dpi=150)
    print("Saved visual comparison to: output_dncnn_comparison.png")


if __name__ == "__main__":
    main()
