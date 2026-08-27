"""
FastAPI backend: end-to-end inference pipeline for the dehazing model.

Endpoints:
    GET  /health                    -> liveness check
    POST /dehaze/image              -> upload one image, get back the dehazed image
    POST /dehaze/video              -> upload a video file, get back the dehazed video (mp4)
    WS   /ws/stream                 -> real-time frame-by-frame streaming (base64 JPEG in/out),
                                        for live bodycam/drone/CCTV feeds

Run:
    uvicorn backend.app:app --host 0.0.0.0 --port 8000 --workers 1

Note on --workers: keep this at 1 per GPU unless you shard the model
across processes; the model is loaded once at startup into a single
in-memory instance shared by all requests.
"""

import os
import sys
import io
import base64
import tempfile
import time

import cv2
import numpy as np
import torch
from fastapi import FastAPI, UploadFile, File, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from utils.common import build_model, load_checkpoint, bgr_to_tensor, tensor_to_bgr

app = FastAPI(title="Smoke/Haze De-hazing Inference API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten this to your frontend's origin in production
    allow_methods=["*"],
    allow_headers=["*"],
)

_model = None
_device = None


@app.on_event("startup")
def load_model_on_startup():
    global _model, _device
    _device = torch.device(config.DEVICE)
    _model = build_model(config.MODEL_NAME).to(_device)
    if os.path.exists(config.CHECKPOINT_PATH):
        load_checkpoint(_model, config.CHECKPOINT_PATH, device=_device)
        print(f"Loaded checkpoint: {config.CHECKPOINT_PATH}")
    else:
        print(
            f"WARNING: no checkpoint found at {config.CHECKPOINT_PATH}. "
            f"Running with randomly initialized weights — train the model first."
        )
    _model.eval()
    print(f"Model ready on {_device}")


def _run_frame(frame_bgr: np.ndarray) -> np.ndarray:
    tensor = bgr_to_tensor(frame_bgr).unsqueeze(0).to(_device)
    with torch.no_grad():
        out = _model(tensor)[0]
    return tensor_to_bgr(out)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": str(_device),
        "model": config.MODEL_NAME,
        "checkpoint_loaded": os.path.exists(config.CHECKPOINT_PATH),
    }


@app.post("/dehaze/image")
async def dehaze_image_endpoint(file: UploadFile = File(...)):
    if _model is None:
        raise HTTPException(503, "Model not loaded yet")

    contents = await file.read()
    npimg = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Could not decode uploaded image")

    t0 = time.time()
    result = _run_frame(img)
    latency_ms = (time.time() - t0) * 1000

    ok, buf = cv2.imencode(".jpg", result, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise HTTPException(500, "Failed to encode output image")

    return StreamingResponse(
        io.BytesIO(buf.tobytes()),
        media_type="image/jpeg",
        headers={"X-Inference-Latency-Ms": f"{latency_ms:.1f}"},
    )


@app.post("/dehaze/video")
async def dehaze_video_endpoint(file: UploadFile = File(...)):
    if _model is None:
        raise HTTPException(503, "Model not loaded yet")

    suffix = os.path.splitext(file.filename or "input.mp4")[1] or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_in:
        tmp_in.write(await file.read())
        in_path = tmp_in.name

    out_path = in_path + "_dehazed.mp4"
    cap = cv2.VideoCapture(in_path)
    if not cap.isOpened():
        os.unlink(in_path)
        raise HTTPException(400, "Could not open uploaded video")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if w > config.MAX_STREAM_WIDTH:
        scale = config.MAX_STREAM_WIDTH / w
        w, h = config.MAX_STREAM_WIDTH, int(h * scale)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.resize(frame, (w, h))
            result = _run_frame(frame)
            writer.write(result)
    finally:
        cap.release()
        writer.release()
        os.unlink(in_path)

    def iterfile():
        with open(out_path, "rb") as f:
            yield from f
        os.unlink(out_path)

    return StreamingResponse(iterfile(), media_type="video/mp4")


@app.websocket("/ws/stream")
async def stream_endpoint(ws: WebSocket):
    """
    Real-time streaming protocol (JSON over WebSocket):
      client -> server: {"frame": "<base64 JPEG>"}
      server -> client: {"frame": "<base64 JPEG>", "latency_ms": float}

    Intended for a live bodycam/drone/CCTV client pushing frames as
    fast as it can capture them, receiving dehazed frames back for
    display or further processing (e.g. a detection overlay drawn
    client-side).
    """
    await ws.accept()
    if _model is None:
        await ws.close(code=1011, reason="Model not loaded")
        return
    try:
        while True:
            msg = await ws.receive_json()
            b64 = msg.get("frame")
            if not b64:
                continue
            raw = base64.b64decode(b64)
            npimg = np.frombuffer(raw, np.uint8)
            frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
            if frame is None:
                await ws.send_json({"error": "bad frame"})
                continue

            t0 = time.time()
            result = _run_frame(frame)
            latency_ms = (time.time() - t0) * 1000

            ok, buf = cv2.imencode(".jpg", result, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            out_b64 = base64.b64encode(buf.tobytes()).decode("utf-8")
            await ws.send_json({"frame": out_b64, "latency_ms": round(latency_ms, 1)})
    except WebSocketDisconnect:
        pass
