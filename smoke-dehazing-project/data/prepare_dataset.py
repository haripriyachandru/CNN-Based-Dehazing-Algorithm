"""
Dataset preparation.

Option A (recommended): download a real haze dataset such as RESIDE
(https://sites.google.com/view/reside-dehaze-datasets) which ships
paired hazy/clear (ITS = indoor, OTS = outdoor) images. Unzip it so
that hazy images land in data/train/hazy and their clean counterparts
in data/train/clear.

Option B (this script): synthesize hazy/smoky training pairs from any
folder of clean images using the atmospheric scattering model:

    I(x) = J(x) * t(x) + A * (1 - t(x))

This is useful to (a) bootstrap training before you have a real
dataset, and (b) generate fire/smoke-specific augmented pairs from
your own clean CCTV/bodycam footage of corridors, rooms, stairwells,
etc., so the model specializes on the kind of scenes it will actually
see in an emergency-response deployment.

Usage:
    python data/prepare_dataset.py \
        --clean_dir data/raw_clean_images \
        --out_dir data/train \
        --n_variants 3
"""

import os
import argparse
import random
from glob import glob

import cv2
import numpy as np
from tqdm import tqdm


def synthesize_haze(img: np.ndarray, beta: float, A: float) -> np.ndarray:
    """img: HxWx3 float32 in [0,1]. beta: scattering coefficient
    (higher = thicker haze/smoke). A: atmospheric light in [0,1]
    (smoke tends to have a higher, greyer A than outdoor haze)."""
    h, w = img.shape[:2]
    # depth proxy: darker/farther pixels get simulated as "deeper" in
    # the scene using a radial + vertical gradient, a cheap stand-in
    # for a real depth map when none is available
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = w / 2, h * 0.35
    depth = np.sqrt(((xx - cx) / w) ** 2 + ((yy - cy) / h) ** 2)
    depth = depth / depth.max()
    depth = 0.3 + 0.7 * depth  # avoid t(x)=0 at the exact center

    t = np.exp(-beta * depth)
    t = t[..., None]

    hazy = img * t + A * (1 - t)
    return np.clip(hazy, 0, 1)


def add_smoke_texture(img: np.ndarray, strength: float) -> np.ndarray:
    """Layer low-frequency Perlin-like noise on top to mimic uneven
    smoke plumes rather than uniform haze."""
    h, w = img.shape[:2]
    noise = np.random.randn(h // 8, w // 8, 1).astype(np.float32)
    noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    noise = cv2.GaussianBlur(noise, (0, 0), sigmaX=w / 12)
    noise = (noise - noise.min()) / (noise.max() - noise.min() + 1e-8)
    noise = noise[..., None] * strength
    smoky = img * (1 - noise) + noise * 0.85  # blend toward grey smoke color
    return np.clip(smoky, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean_dir", required=True, help="folder of clean, haze-free images")
    ap.add_argument("--out_dir", required=True, help="output folder, will contain hazy/ and clear/")
    ap.add_argument("--n_variants", type=int, default=2, help="synthetic hazy variants per clean image")
    ap.add_argument("--min_beta", type=float, default=0.6)
    ap.add_argument("--max_beta", type=float, default=1.8)
    args = ap.parse_args()

    hazy_out = os.path.join(args.out_dir, "hazy")
    clear_out = os.path.join(args.out_dir, "clear")
    os.makedirs(hazy_out, exist_ok=True)
    os.makedirs(clear_out, exist_ok=True)

    files = sorted(
        glob(os.path.join(args.clean_dir, "*.jpg"))
        + glob(os.path.join(args.clean_dir, "*.png"))
        + glob(os.path.join(args.clean_dir, "*.jpeg"))
    )
    if not files:
        raise FileNotFoundError(f"No images found in {args.clean_dir}")

    idx = 0
    for path in tqdm(files, desc="Synthesizing haze/smoke pairs"):
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        clear_name = f"{idx:05d}.png"
        cv2.imwrite(
            os.path.join(clear_out, clear_name),
            cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2BGR),
        )

        for v in range(args.n_variants):
            beta = random.uniform(args.min_beta, args.max_beta)
            A = random.uniform(0.65, 0.9)  # smoke tends toward grey-white
            hazy = synthesize_haze(img, beta=beta, A=A)
            if random.random() < 0.6:
                hazy = add_smoke_texture(hazy, strength=random.uniform(0.15, 0.4))

            hazy_name = f"{idx:05d}_{v}.png"
            cv2.imwrite(
                os.path.join(hazy_out, hazy_name),
                cv2.cvtColor((hazy * 255).astype(np.uint8), cv2.COLOR_RGB2BGR),
            )
        idx += 1

    print(f"Done. {idx} clean images -> {idx * args.n_variants} synthetic hazy/smoky images")
    print(f"clear/: {clear_out}")
    print(f"hazy/:  {hazy_out}")
    print(
        "\nNote: utils/dataset.py maps 'NNNNN_V.png' -> 'NNNNN.png' via "
        "strip_haze_suffix(). If you mix in a real dataset (e.g. RESIDE) "
        "with a different naming scheme, adjust that regex accordingly."
    )


if __name__ == "__main__":
    main()
