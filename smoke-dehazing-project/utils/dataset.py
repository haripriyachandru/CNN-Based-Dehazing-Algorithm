"""
Paired hazy/clear image dataset.

Expected folder layout (RESIDE-style — works with ITS/OTS/your own
fire-scene captures):

    data/train/hazy/0001.png
    data/train/clear/0001.png
    data/train/hazy/0002.png
    data/train/clear/0002.png
    ...

hazy/<name> and clear/<name> must share the same filename. If your raw
dataset uses a naming convention like "0001_0.9_0.16.jpg" (hazy) mapped
to "0001.jpg" (clear), see `strip_haze_suffix()` below — adjust the
regex to match your dataset's convention (RESIDE ITS/OTS use this
pattern).
"""

import os
import re
import random
from glob import glob

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF


HAZE_SUFFIX_RE = re.compile(r"^(\d+)(_.*)?\.(jpg|jpeg|png)$", re.IGNORECASE)


def strip_haze_suffix(filename: str) -> str:
    """Map a RESIDE-style hazy filename ('0001_0.9_0.16.jpg') to its
    clean counterpart ('0001.jpg' or '0001.png'). Adjust if your
    dataset's naming differs."""
    m = HAZE_SUFFIX_RE.match(filename)
    if m:
        return m.group(1) + "." + m.group(3)
    return filename


class DehazeDataset(Dataset):
    def __init__(self, hazy_dir, clear_dir, image_size=480, augment=True):
        self.hazy_dir = hazy_dir
        self.clear_dir = clear_dir
        self.image_size = image_size
        self.augment = augment

        self.hazy_files = sorted(
            glob(os.path.join(hazy_dir, "*.jpg"))
            + glob(os.path.join(hazy_dir, "*.jpeg"))
            + glob(os.path.join(hazy_dir, "*.png"))
        )
        if not self.hazy_files:
            raise FileNotFoundError(
                f"No hazy images found in {hazy_dir}. "
                f"Run data/prepare_dataset.py first or check the path."
            )

        self.pairs = []
        for hazy_path in self.hazy_files:
            fname = os.path.basename(hazy_path)
            clear_name = strip_haze_suffix(fname)
            clear_path = os.path.join(clear_dir, clear_name)
            if os.path.exists(clear_path):
                self.pairs.append((hazy_path, clear_path))

        if not self.pairs:
            raise FileNotFoundError(
                f"Found {len(self.hazy_files)} hazy images but none matched a "
                f"clear counterpart in {clear_dir}. Check strip_haze_suffix() "
                f"against your dataset's naming convention."
            )

    def __len__(self):
        return len(self.pairs)

    def _load(self, path):
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(f"Could not read image: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img

    def __getitem__(self, idx):
        hazy_path, clear_path = self.pairs[idx]
        hazy = self._load(hazy_path)
        clear = self._load(clear_path)

        h, w = hazy.shape[:2]
        s = self.image_size
        # resize shorter side then random/center crop to a square for
        # batching; keeps aspect distortion minimal
        scale = s / min(h, w)
        hazy = cv2.resize(hazy, (int(w * scale), int(h * scale)))
        clear = cv2.resize(clear, (int(w * scale), int(h * scale)))

        H, W = hazy.shape[:2]
        if self.augment:
            top = random.randint(0, max(0, H - s))
            left = random.randint(0, max(0, W - s))
        else:
            top = max(0, (H - s) // 2)
            left = max(0, (W - s) // 2)
        hazy = hazy[top: top + s, left: left + s]
        clear = clear[top: top + s, left: left + s]

        hazy_t = TF.to_tensor(hazy.copy())
        clear_t = TF.to_tensor(clear.copy())

        if self.augment:
            if random.random() < 0.5:
                hazy_t = TF.hflip(hazy_t)
                clear_t = TF.hflip(clear_t)
            if random.random() < 0.3:
                angle = random.choice([0, 90, 180, 270])
                if angle:
                    hazy_t = TF.rotate(hazy_t, angle)
                    clear_t = TF.rotate(clear_t, angle)
            if random.random() < 0.3:
                factor = random.uniform(0.85, 1.15)
                hazy_t = torch.clamp(hazy_t * factor, 0, 1)

        return hazy_t, clear_t


if __name__ == "__main__":
    import sys
    hazy_dir = sys.argv[1] if len(sys.argv) > 1 else "data/train/hazy"
    clear_dir = sys.argv[2] if len(sys.argv) > 2 else "data/train/clear"
    ds = DehazeDataset(hazy_dir, clear_dir)
    print(f"Loaded {len(ds)} paired samples")
    h, c = ds[0]
    print("hazy tensor:", h.shape, "clear tensor:", c.shape)
