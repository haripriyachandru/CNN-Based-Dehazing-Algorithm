"""
Export the trained model to ONNX for edge deployment (Jetson, TensorRT,
OpenVINO, mobile) where you want lower latency than raw PyTorch, e.g.
on a helmet-cam or drone-mounted compute unit.

    python utils/onnx_export.py --checkpoint weights/aod_net_best.pth --output weights/aod_net.onnx
"""

import argparse
import torch

import config
from utils.common import build_model, load_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=config.CHECKPOINT_PATH)
    ap.add_argument("--output", default=config.ONNX_EXPORT_PATH)
    ap.add_argument("--model", default=config.MODEL_NAME, choices=["aod", "unet"])
    ap.add_argument("--size", type=int, default=config.IMAGE_SIZE)
    args = ap.parse_args()

    model = build_model(args.model)
    load_checkpoint(model, args.checkpoint, device="cpu")
    model.eval()

    dummy = torch.randn(1, 3, args.size, args.size)
    torch.onnx.export(
        model,
        dummy,
        args.output,
        input_names=["hazy_input"],
        output_names=["clean_output"],
        dynamic_axes={
            "hazy_input": {0: "batch", 2: "height", 3: "width"},
            "clean_output": {0: "batch", 2: "height", 3: "width"},
        },
        opset_version=17,
    )
    print(f"Exported ONNX model to {args.output}")
    print("Verify with: python -c \"import onnx; onnx.checker.check_model(onnx.load('%s'))\"" % args.output)


if __name__ == "__main__":
    main()
