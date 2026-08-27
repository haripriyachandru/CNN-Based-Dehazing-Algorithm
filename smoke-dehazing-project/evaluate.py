"""
Evaluate a trained checkpoint on the held-out test set.

    python evaluate.py --checkpoint weights/aod_net_best.pth
"""

import argparse
import torch
from torch.utils.data import DataLoader

import config
from utils.dataset import DehazeDataset
from utils.metrics import ssim, psnr
from utils.common import build_model, load_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, default=config.CHECKPOINT_PATH)
    ap.add_argument("--model", type=str, default=config.MODEL_NAME, choices=["aod", "unet"])
    ap.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    args = ap.parse_args()

    device = torch.device(config.DEVICE)
    model = build_model(args.model).to(device)
    load_checkpoint(model, args.checkpoint, device=device)
    model.eval()

    test_ds = DehazeDataset(config.TEST_HAZY_DIR, config.TEST_CLEAR_DIR, config.IMAGE_SIZE, augment=False)
    loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=config.NUM_WORKERS)

    total_psnr = total_ssim = 0.0
    n = 0
    with torch.no_grad():
        for hazy, clear in loader:
            hazy, clear = hazy.to(device), clear.to(device)
            pred = model(hazy)
            bs = hazy.size(0)
            total_psnr += psnr(pred, clear).item() * bs
            total_ssim += ssim(pred, clear).item() * bs
            n += bs

    print(f"Test set: {n} images")
    print(f"Mean PSNR: {total_psnr / n:.2f} dB")
    print(f"Mean SSIM: {total_ssim / n:.4f}")


if __name__ == "__main__":
    main()
