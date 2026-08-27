"""
Real-time / offline video (or webcam / RTSP body-cam feed) dehazing,
with an optional object-detection overlay so a smoke-filled scene not
only becomes visually clearer but also gets people/exits/objects
boxed for a responder to act on immediately.

Examples:
    # process a recorded file
    python inference/video_dehaze.py --source samples/fire_corridor.mp4 --output out/clear_corridor.mp4

    # live webcam / bodycam, show a side-by-side window, no file saved
    python inference/video_dehaze.py --source 0 --display

    # RTSP stream from a drone/bodycam + object detection boxes
    python inference/video_dehaze.py --source rtsp://192.168.1.50/stream --detect --display
"""

import os
import sys
import time
import argparse

import cv2
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from utils.common import build_model, load_checkpoint, bgr_to_tensor, tensor_to_bgr


def load_detector():
    """Lazy-load YOLOv8n (via ultralytics) only if --detect is used, so
    the core dehazing pipeline has no hard dependency on it."""
    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise ImportError(
            "Object detection requires `pip install ultralytics`. "
            "Run without --detect to skip this, or install it."
        ) from e
    return YOLO("yolov8n.pt")  # auto-downloads pretrained COCO weights on first run


def draw_detections(frame, results):
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        conf = float(box.conf[0])
        cls_name = results.names[int(box.cls[0])]
        if conf < config.CONF_DETECT:
            continue
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        label = f"{cls_name} {conf:.2f}"
        cv2.putText(frame, label, (x1, max(0, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="video file path, RTSP URL, or webcam index (e.g. 0)")
    ap.add_argument("--output", default=None, help="path to save the processed video (mp4)")
    ap.add_argument("--checkpoint", default=config.CHECKPOINT_PATH)
    ap.add_argument("--model", default=config.MODEL_NAME, choices=["aod", "unet"])
    ap.add_argument("--detect", action="store_true", help="run YOLOv8 object detection on dehazed frames")
    ap.add_argument("--display", action="store_true", help="show a live preview window (original | dehazed)")
    ap.add_argument("--max_width", type=int, default=config.MAX_STREAM_WIDTH)
    args = ap.parse_args()

    device = torch.device(config.DEVICE)
    model = build_model(args.model).to(device)
    load_checkpoint(model, args.checkpoint, device=device)
    model.eval()

    detector = load_detector() if args.detect else None

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {args.source}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25
    writer = None

    frame_count, t_start = 0, time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            h, w = frame.shape[:2]
            if w > args.max_width:
                scale = args.max_width / w
                frame = cv2.resize(frame, (args.max_width, int(h * scale)))

            tensor = bgr_to_tensor(frame).unsqueeze(0).to(device)
            with torch.no_grad():
                out = model(tensor)[0]
            dehazed = tensor_to_bgr(out)

            if detector is not None:
                results = detector.predict(dehazed, verbose=False)[0]
                dehazed = draw_detections(dehazed, results)

            frame_count += 1
            elapsed = time.time() - t_start
            fps = frame_count / elapsed if elapsed > 0 else 0.0
            cv2.putText(dehazed, f"FPS: {fps:.1f}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            if args.output:
                if writer is None:
                    out_fps = config.VIDEO_OUTPUT_FPS or src_fps
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
                    writer = cv2.VideoWriter(args.output, fourcc, out_fps,
                                              (dehazed.shape[1], dehazed.shape[0]))
                writer.write(dehazed)

            if args.display:
                side_by_side = cv2.hconcat([frame, dehazed])
                cv2.imshow("original | dehazed", side_by_side)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    print(f"Processed {frame_count} frames, avg FPS: {frame_count / max(time.time() - t_start, 1e-6):.1f}")
    if args.output:
        print(f"Saved output video to {args.output}")


if __name__ == "__main__":
    main()
