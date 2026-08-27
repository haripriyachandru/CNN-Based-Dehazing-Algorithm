"""
SSIM (Structural Similarity) and PSNR, implemented directly in PyTorch
so they can be used both as evaluation metrics and as a differentiable
training loss term (1 - SSIM). This is what the resume bullet
"optimize the model for high structural similarity (SSIM)" refers to
in this project.
"""

import torch
import torch.nn.functional as F


def _gaussian_window(window_size: int, sigma: float, channels: int, device):
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window_2d = g[:, None] @ g[None, :]
    window = window_2d.expand(channels, 1, window_size, window_size).contiguous()
    return window


def ssim(img1, img2, window_size=11, sigma=1.5, data_range=1.0, eps=1e-8):
    """Differentiable SSIM. img1/img2: (B, C, H, W), values in [0, data_range]."""
    channels = img1.shape[1]
    window = _gaussian_window(window_size, sigma, channels, img1.device).to(img1.dtype)
    pad = window_size // 2

    mu1 = F.conv2d(img1, window, padding=pad, groups=channels)
    mu2 = F.conv2d(img2, window, padding=pad, groups=channels)

    mu1_sq, mu2_sq, mu1_mu2 = mu1 ** 2, mu2 ** 2, mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=pad, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=pad, groups=channels) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=pad, groups=channels) - mu1_mu2

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    numerator = (2 * mu1_mu2 + c1) * (2 * sigma12 + c2)
    denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + eps

    ssim_map = numerator / denominator
    return ssim_map.mean()


class SSIMLoss(torch.nn.Module):
    def __init__(self, window_size=11):
        super().__init__()
        self.window_size = window_size

    def forward(self, pred, target):
        return 1.0 - ssim(pred, target, window_size=self.window_size)


def psnr(img1, img2, data_range=1.0, eps=1e-8):
    """Peak Signal-to-Noise Ratio, in dB."""
    mse = F.mse_loss(img1, img2)
    if mse.item() < eps:
        return torch.tensor(99.0, device=img1.device)
    return 10 * torch.log10((data_range ** 2) / mse)


if __name__ == "__main__":
    a = torch.rand(2, 3, 128, 128)
    b = a + torch.randn_like(a) * 0.05
    b = b.clamp(0, 1)
    print("SSIM:", ssim(a, b).item())
    print("PSNR:", psnr(a, b).item())
