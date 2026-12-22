"""
02_srcnn_super_resolution_pytorch.py
====================================
SRCNN (Super-Resolution Convolutional Neural Network) Tutorial in PyTorch.
Implements the classic 3-layer architecture (9x9 -> 1x1 -> 5x5) from Dong et al.
Demonstrates patch-based training and compares Bicubic vs. SRCNN using PSNR & SSIM.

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


class SRCNN(nn.Module):
    """3-Layer Super-Resolution CNN (9-1-5 kernels)."""

    def __init__(self, num_channels: int = 3):
        super().__init__()
        # 1. Patch extraction and representation
        self.conv1 = nn.Conv2d(num_channels, 64, kernel_size=9, padding=4)
        # 2. Non-linear mapping
        self.conv2 = nn.Conv2d(64, 32, kernel_size=1, padding=0)
        # 3. Reconstruction
        self.conv3 = nn.Conv2d(32, num_channels, kernel_size=5, padding=2)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.conv1(x))
        out = self.relu(self.conv2(out))
        out = self.conv3(out)
        return out


def to_tensor(img_np: np.ndarray) -> torch.Tensor:
    """Convert HWC uint8 [0,255] numpy image to NCHW float32 [0,1] tensor."""
    return torch.from_numpy(img_np.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)


def to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """Convert NCHW float32 [0,1] tensor to HWC uint8 [0,255] numpy image."""
    arr = tensor.squeeze(0).detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    return (arr * 255.0).round().astype(np.uint8)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running SRCNN demo on: {device}")

    # 1. Load clean HR image and 4x LR image
    hr_img = Image.open("sample_clean_hr.png").convert("RGB")
    lr_img = Image.open("sample_low_res.png").convert("RGB")

    # SRCNN requires pre-upsampling the LR image to target HR size using Bicubic
    bicubic_img = lr_img.resize(hr_img.size, Image.Resampling.BICUBIC)

    hr_np = np.array(hr_img)
    bicubic_np = np.array(bicubic_img)

    bicubic_psnr = psnr(hr_np, bicubic_np, data_range=255)
    bicubic_ssim = ssim(hr_np, bicubic_np, channel_axis=2, data_range=255)
    print(f"Bicubic Baseline | PSNR: {bicubic_psnr:.2f} dB | SSIM: {bicubic_ssim:.4f}")

    # 2. Initialize SRCNN, MSE Loss, and Adam Optimizer
    model = SRCNN(num_channels=3).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    x_input = to_tensor(bicubic_np).to(device)
    y_target = to_tensor(hr_np).to(device)

    # 3. Quick demonstration training loop (for classroom demo; real models train on DIV2K/T91)
    epochs = 60
    model.train()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        pred = model(x_input)
        loss = criterion(pred, y_target)
        loss.backward()
        optimizer.step()

        if epoch % 15 == 0 or epoch == 1:
            print(f"Epoch [{epoch:02d}/{epochs}] | MSE Loss: {loss.item():.6f}")

    # 4. Evaluate SRCNN output
    model.eval()
    with torch.no_grad():
        sr_out = to_numpy(model(x_input))

    sr_psnr = psnr(hr_np, sr_out, data_range=255)
    sr_ssim = ssim(hr_np, sr_out, channel_axis=2, data_range=255)
    print(f"SRCNN Output     | PSNR: {sr_psnr:.2f} dB | SSIM: {sr_ssim:.4f}")

    # 5. Save visual comparison
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, im, title in zip(
        axes,
        [bicubic_np, sr_out, hr_np],
        [
            f"Bicubic 4x\nPSNR: {bicubic_psnr:.2f} dB",
            f"SRCNN 4x\nPSNR: {sr_psnr:.2f} dB",
            "Ground Truth (HR)",
        ],
    ):
        ax.imshow(im)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig("output_srcnn_comparison.png", dpi=150)
    print("Saved visual comparison to: output_srcnn_comparison.png")


if __name__ == "__main__":
    main()
