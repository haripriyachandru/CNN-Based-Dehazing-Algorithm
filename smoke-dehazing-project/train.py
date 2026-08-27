"""
Train the dehazing CNN.

    python train.py
    python train.py --epochs 40 --batch_size 8 --model aod

Logs train/val loss, PSNR and SSIM per epoch, checkpoints the best
(highest val SSIM) and the latest model to weights/.
"""

import os
import argparse
import time

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

import config
from utils.dataset import DehazeDataset
from utils.metrics import ssim, psnr, SSIMLoss
from utils.common import set_seed, save_checkpoint, build_model


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=config.NUM_EPOCHS)
    ap.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    ap.add_argument("--model", type=str, default=config.MODEL_NAME, choices=["aod", "unet"])
    ap.add_argument("--resume", type=str, default=None, help="path to checkpoint to resume from")
    return ap.parse_args()


def run_epoch(model, loader, optimizer, mse_loss, ssim_loss, device, train: bool):
    model.train() if train else model.eval()
    total_loss = total_psnr = total_ssim = 0.0
    n = 0

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for hazy, clear in loader:
            hazy, clear = hazy.to(device), clear.to(device)

            if train:
                optimizer.zero_grad()

            pred = model(hazy)
            loss = config.MSE_WEIGHT * mse_loss(pred, clear) + config.SSIM_WEIGHT * ssim_loss(pred, clear)

            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP_NORM)
                optimizer.step()

            batch_size = hazy.size(0)
            total_loss += loss.item() * batch_size
            with torch.no_grad():
                total_psnr += psnr(pred, clear).item() * batch_size
                total_ssim += ssim(pred, clear).item() * batch_size
            n += batch_size

    return total_loss / n, total_psnr / n, total_ssim / n


def main():
    args = parse_args()
    set_seed(config.SEED)
    device = torch.device(config.DEVICE)
    print(f"Using device: {device}")

    train_ds = DehazeDataset(config.TRAIN_HAZY_DIR, config.TRAIN_CLEAR_DIR, config.IMAGE_SIZE, augment=True)
    val_ds = DehazeDataset(config.VAL_HAZY_DIR, config.VAL_CLEAR_DIR, config.IMAGE_SIZE, augment=False)
    print(f"Train samples: {len(train_ds)} | Val samples: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               num_workers=config.NUM_WORKERS, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=config.NUM_WORKERS, pin_memory=True)

    model = build_model(args.model).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=config.LR_STEP_SIZE, gamma=config.LR_GAMMA)

    mse_loss = torch.nn.MSELoss()
    ssim_loss = SSIMLoss()

    start_epoch, best_ssim = 0, 0.0
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = ckpt.get("epoch", 0)
        best_ssim = ckpt.get("best_ssim", 0.0)
        print(f"Resumed from {args.resume} at epoch {start_epoch}, best SSIM {best_ssim:.4f}")

    writer = SummaryWriter(log_dir=os.path.join(config.LOG_DIR, args.model))

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        train_loss, train_psnr, train_ssim = run_epoch(
            model, train_loader, optimizer, mse_loss, ssim_loss, device, train=True
        )
        val_loss, val_psnr, val_ssim = run_epoch(
            model, val_loader, optimizer, mse_loss, ssim_loss, device, train=False
        )
        scheduler.step()
        dt = time.time() - t0

        print(
            f"[Epoch {epoch + 1}/{args.epochs}] "
            f"train_loss={train_loss:.4f} train_psnr={train_psnr:.2f} train_ssim={train_ssim:.4f} | "
            f"val_loss={val_loss:.4f} val_psnr={val_psnr:.2f} val_ssim={val_ssim:.4f} | "
            f"{dt:.1f}s"
        )

        writer.add_scalars("loss", {"train": train_loss, "val": val_loss}, epoch)
        writer.add_scalars("psnr", {"train": train_psnr, "val": val_psnr}, epoch)
        writer.add_scalars("ssim", {"train": train_ssim, "val": val_ssim}, epoch)

        save_checkpoint(model, optimizer, epoch + 1, best_ssim, config.LAST_CHECKPOINT_PATH)
        if val_ssim > best_ssim:
            best_ssim = val_ssim
            save_checkpoint(model, optimizer, epoch + 1, best_ssim, config.CHECKPOINT_PATH)
            print(f"  -> new best model saved (val SSIM {best_ssim:.4f})")

    writer.close()
    print(f"Training complete. Best val SSIM: {best_ssim:.4f}")
    print(f"Best checkpoint: {config.CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
