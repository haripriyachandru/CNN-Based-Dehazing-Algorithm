"""
AOD-Net (All-in-One Dehazing Network)
Reference: Li et al., "AOD-Net: All-in-One Dehazing Network", ICCV 2017.

Why this architecture:
- Learns the parameters of the Atmospheric Scattering Model directly:
      I(x) = J(x) * t(x) + A * (1 - t(x))
  instead of estimating transmission map t(x) and atmospheric light A
  separately (as classic DCP-based methods do). AOD-Net reformulates
  this into a single unified variable K(x):
      J(x) = K(x) * I(x) - K(x) + b
  and trains a light CNN (<20k params) to regress K(x) directly from
  the hazy/smoky input. This makes it fast enough for real-time video
  (100+ FPS on a single GPU, 10-20 FPS on CPU at 480p) which matters
  for an emergency-response / firefighting use case where you need
  live feed clarity, not offline batch processing.
"""

import torch
import torch.nn as nn


class AODNet(nn.Module):
    def __init__(self):
        super(AODNet, self).__init__()
        self.relu = nn.ReLU(inplace=True)

        # 5 conv layers with dense (concat) skip connections, matching
        # the original paper's design. Kernel sizes 1/3/5/7/3 mix
        # receptive fields to capture haze/smoke of different scales.
        self.e_conv1 = nn.Conv2d(3, 3, kernel_size=1, stride=1, padding=0, bias=True)
        self.e_conv2 = nn.Conv2d(3, 3, kernel_size=3, stride=1, padding=1, bias=True)
        self.e_conv3 = nn.Conv2d(6, 3, kernel_size=5, stride=1, padding=2, bias=True)
        self.e_conv4 = nn.Conv2d(6, 3, kernel_size=7, stride=1, padding=3, bias=True)
        self.e_conv5 = nn.Conv2d(12, 3, kernel_size=3, stride=1, padding=1, bias=True)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # x: hazy/smoky input, shape (B, 3, H, W), values in [0, 1]
        x1 = self.relu(self.e_conv1(x))
        x2 = self.relu(self.e_conv2(x1))

        cat1 = torch.cat((x1, x2), 1)
        x3 = self.relu(self.e_conv3(cat1))

        cat2 = torch.cat((x2, x3), 1)
        x4 = self.relu(self.e_conv4(cat2))

        cat3 = torch.cat((x1, x2, x3, x4), 1)
        k = self.relu(self.e_conv5(cat3))

        if k.shape != x.shape:
            raise RuntimeError(
                f"K-estimate shape {k.shape} does not match input shape {x.shape}"
            )

        b = 1.0  # bias constant from the atmospheric scattering model
        clean = k * x - k + b
        clean = self.relu(clean)
        return torch.clamp(clean, 0.0, 1.0)


if __name__ == "__main__":
    # quick sanity check / param count
    model = AODNet()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"AOD-Net parameters: {n_params:,}")
    dummy = torch.randn(2, 3, 256, 256).clamp(0, 1)
    out = model(dummy)
    print("input:", dummy.shape, "output:", out.shape)
