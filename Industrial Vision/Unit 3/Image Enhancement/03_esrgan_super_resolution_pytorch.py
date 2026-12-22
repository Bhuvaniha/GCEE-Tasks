"""
03_esrgan_super_resolution_pytorch.py
=====================================
ESRGAN (Enhanced Super-Resolution Generative Adversarial Network) Tutorial
in PyTorch. Implements the RRDB (Residual-in-Residual Dense Block) generator
from Wang et al. (2018) together with a PatchGAN discriminator.

The generator is trained with a combination of:
    - Pixel (L1) loss        -> fidelity / PSNR
    - Adversarial loss       -> sharper, more realistic textures
    - Perceptual loss (VGG)  -> optional, enabled only if torchvision weights
                                are available locally / downloadable.

Demonstrates a 4x upscaling of the sample LR image and compares
Bicubic vs. ESRGAN using PSNR & SSIM.

Requirements:
    pip install torch torchvision numpy pillow matplotlib scikit-image
"""

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim


class ResidualDenseBlock(nn.Module):
    """Residual Dense Block (RDB) with dense connections and a residual scale."""

    def __init__(self, features: int = 64, growth: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(features, growth, 3, 1, 1)
        self.conv2 = nn.Conv2d(features + growth, growth, 3, 1, 1)
        self.conv3 = nn.Conv2d(features + 2 * growth, growth, 3, 1, 1)
        self.conv4 = nn.Conv2d(features + 3 * growth, growth, 3, 1, 1)
        self.conv5 = nn.Conv2d(features + 4 * growth, features, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    """Residual-in-Residual Dense Block = 3 stacked RDBs with a residual scale."""

    def __init__(self, features: int = 64, growth: int = 32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(features, growth)
        self.rdb2 = ResidualDenseBlock(features, growth)
        self.rdb3 = ResidualDenseBlock(features, growth)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.rdb3(self.rdb2(self.rdb1(x)))
        return out * 0.2 + x


class RRDBNet(nn.Module):
    """ESRGAN Generator: RRDB trunk + nearest-neighbour upsample + conv."""

    def __init__(self, in_channels: int = 3, out_channels: int = 3,
                 features: int = 64, num_rrdb: int = 3, scale: int = 4):
        super().__init__()
        self.scale = scale
        self.conv_first = nn.Conv2d(in_channels, features, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(features) for _ in range(num_rrdb)])
        self.conv_body = nn.Conv2d(features, features, 3, 1, 1)

        num_upsample = int(np.log2(scale))
        up_layers = []
        for _ in range(num_upsample):
            up_layers += [
                nn.Conv2d(features, features, 3, 1, 1),
                nn.Upsample(scale_factor=2, mode="nearest"),
                nn.LeakyReLU(0.2, inplace=True),
            ]
        self.upsample = nn.Sequential(*up_layers)
        self.conv_hr = nn.Conv2d(features, features, 3, 1, 1)
        self.conv_last = nn.Conv2d(features, out_channels, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv_first(x)
        body = self.conv_body(self.body(feat))
        feat = feat + body
        feat = self.lrelu(self.upsample(feat))
        out = self.conv_last(self.lrelu(self.conv_hr(feat)))
        # Global residual: bicubic-upsampled input + learned residual
        base = F.interpolate(x, scale_factor=self.scale, mode="bicubic",
                             align_corners=False)
        return out + base


class PatchDiscriminator(nn.Module):
    """Lightweight PatchGAN discriminator (real vs. fake patches)."""

    def __init__(self, channels: int = 3, features: int = 64):
        super().__init__()

        def block(cin, cout, stride):
            return [
                nn.Conv2d(cin, cout, 4, stride, 1),
                nn.BatchNorm2d(cout),
                nn.LeakyReLU(0.2, inplace=True),
            ]

        self.net = nn.Sequential(
            nn.Conv2d(channels, features, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            *block(features, features * 2, 2),
            *block(features * 2, features * 4, 2),
            *block(features * 4, features * 8, 2),
            nn.Conv2d(features * 8, 1, 3, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def to_tensor(img_np: np.ndarray) -> torch.Tensor:
    """Convert HWC uint8 [0,255] numpy image to NCHW float32 [0,1] tensor."""
    return torch.from_numpy(img_np.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)


def to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """Convert NCHW float32 [0,1] tensor to HWC uint8 [0,255] numpy image."""
    arr = tensor.squeeze(0).detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    return (arr * 255.0).round().astype(np.uint8)


def build_vgg_perceptual(device: torch.device):
    """Return a VGG19 feature extractor if torchvision weights are usable."""
    try:
        import torchvision
        from torchvision.models import vgg19, VGG19_Weights

        try:
            weights = VGG19_Weights.DEFAULT
            vgg = vgg19(weights=weights).features[:35].to(device).eval()
        except Exception:
            vgg = vgg19(pretrained=False).features[:35].to(device).eval()
        for p in vgg.parameters():
            p.requires_grad = False
        print("Perceptual loss: VGG19 features enabled.")
        return vgg
    except Exception as exc:
        print(f"Perceptual loss disabled ({exc}). Using pixel + adversarial only.")
        return None


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running ESRGAN demo on: {device}")

    # 1. Load clean HR image and 4x LR image
    hr_img = Image.open("sample_clean_hr.png").convert("RGB")
    lr_img = Image.open("sample_low_res.png").convert("RGB")

    bicubic_img = lr_img.resize(hr_img.size, Image.Resampling.BICUBIC)
    hr_np = np.array(hr_img)
    lr_np = np.array(lr_img)
    bicubic_np = np.array(bicubic_img)

    bicubic_psnr = psnr(hr_np, bicubic_np, data_range=255)
    bicubic_ssim = ssim(hr_np, bicubic_np, channel_axis=2, data_range=255)
    print(f"Bicubic Baseline | PSNR: {bicubic_psnr:.2f} dB | SSIM: {bicubic_ssim:.4f}")

    # 2. Build generator + discriminator
    scale = hr_img.size[0] // lr_img.size[0]
    generator = RRDBNet(in_channels=3, out_channels=3, features=64,
                        num_rrdb=3, scale=scale).to(device)
    discriminator = PatchDiscriminator(channels=3, features=64).to(device)

    vgg = build_vgg_perceptual(device)

    opt_g = torch.optim.Adam(generator.parameters(), lr=1e-4, betas=(0.9, 0.99))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=1e-4, betas=(0.9, 0.99))
    bce = nn.BCEWithLogitsLoss()
    l1 = nn.L1Loss()

    x_lr = to_tensor(lr_np).to(device)
    y_hr = to_tensor(hr_np).to(device)

    # Loss weights (ESRGAN defaults)
    w_pixel, w_percep, w_adv = 1e-2, 1.0, 5e-3

    # 3. Quick adversarial training loop (classroom demo; real models use DIV2K)
    epochs = 60
    for epoch in range(1, epochs + 1):
        generator.train()
        discriminator.train()

        # ---- Train Discriminator ----
        opt_d.zero_grad()
        with torch.no_grad():
            fake = generator(x_lr)
        real_pred = discriminator(y_hr)
        fake_pred = discriminator(fake.detach())
        loss_d = 0.5 * (bce(real_pred, torch.ones_like(real_pred)) +
                        bce(fake_pred, torch.zeros_like(fake_pred)))
        loss_d.backward()
        opt_d.step()

        # ---- Train Generator ----
        opt_g.zero_grad()
        fake = generator(x_lr)
        loss_pixel = l1(fake, y_hr)
        loss_adv = bce(discriminator(fake), torch.ones_like(discriminator(fake)))

        loss_percep = torch.tensor(0.0, device=device)
        if vgg is not None:
            loss_percep = l1(vgg(fake), vgg(y_hr))

        loss_g = w_pixel * loss_pixel + w_percep * loss_percep + w_adv * loss_adv
        loss_g.backward()
        opt_g.step()

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch [{epoch:02d}/{epochs}] | G: {loss_g.item():.4f} "
                  f"(pix {loss_pixel.item():.4f}, adv {loss_adv.item():.4f}) "
                  f"| D: {loss_d.item():.4f}")

    # 4. Evaluate ESRGAN output
    generator.eval()
    with torch.no_grad():
        sr_out = to_numpy(generator(x_lr))

    sr_psnr = psnr(hr_np, sr_out, data_range=255)
    sr_ssim = ssim(hr_np, sr_out, channel_axis=2, data_range=255)
    print(f"ESRGAN Output    | PSNR: {sr_psnr:.2f} dB | SSIM: {sr_ssim:.4f}")

    # 5. Save visual comparison
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, im, title in zip(
        axes,
        [bicubic_np, sr_out, hr_np],
        [
            f"Bicubic {scale}x\nPSNR: {bicubic_psnr:.2f} dB",
            f"ESRGAN {scale}x\nPSNR: {sr_psnr:.2f} dB",
            "Ground Truth (HR)",
        ],
    ):
        ax.imshow(im)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig("output_esrgan_comparison.png", dpi=150)
    print("Saved visual comparison to: output_esrgan_comparison.png")


if __name__ == "__main__":
    main()
