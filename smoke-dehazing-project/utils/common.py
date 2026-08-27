import os
import random

import numpy as np
import torch
import cv2


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_checkpoint(model, optimizer, epoch, best_ssim, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_ssim": best_ssim,
        },
        path,
    )


def load_checkpoint(model, path, optimizer=None, device="cpu"):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    return ckpt.get("epoch", 0), ckpt.get("best_ssim", 0.0)


def tensor_to_bgr(img_tensor: torch.Tensor) -> np.ndarray:
    """(C,H,W) float tensor in [0,1] -> HxWx3 uint8 BGR numpy image."""
    img = img_tensor.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    img = (img * 255.0).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def bgr_to_tensor(img_bgr: np.ndarray) -> torch.Tensor:
    """HxWx3 uint8 BGR numpy image -> (C,H,W) float tensor in [0,1]."""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(img_rgb).permute(2, 0, 1)


def build_model(model_name: str):
    if model_name == "aod":
        from models.aod_net import AODNet
        return AODNet()
    elif model_name == "unet":
        from models.unet_dehaze import UNetDehaze
        return UNetDehaze()
    raise ValueError(f"Unknown MODEL_NAME '{model_name}' (expected 'aod' or 'unet')")
