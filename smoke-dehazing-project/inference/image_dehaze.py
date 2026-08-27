"""
Dehaze a single image.

    python inference/image_dehaze.py --input samples/smoky_room.jpg --output out/clear_room.jpg
"""

import os
import sys
import argparse

import cv2
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from utils.common import build_model, load_checkpoint, bgr_to_tensor, tensor_to_bgr


def load_model(model_name=config.MODEL_NAME, checkpoint=config.CHECKPOINT_PATH, device=config.DEVICE):
    model = build_model(model_name).to(device)
    load_checkpoint(model, checkpoint, device=device)
    model.eval()
    return model


def dehaze_image(model, img_bgr, device=config.DEVICE):
    tensor = bgr_to_tensor(img_bgr).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(tensor)[0]
    return tensor_to_bgr(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--checkpoint", default=config.CHECKPOINT_PATH)
    ap.add_argument("--model", default=config.MODEL_NAME, choices=["aod", "unet"])
    args = ap.parse_args()

    device = torch.device(config.DEVICE)
    model = load_model(args.model, args.checkpoint, device)

    img = cv2.imread(args.input, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(args.input)

    result = dehaze_image(model, img, device)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    cv2.imwrite(args.output, result)
    print(f"Saved dehazed image to {args.output}")


if __name__ == "__main__":
    main()
