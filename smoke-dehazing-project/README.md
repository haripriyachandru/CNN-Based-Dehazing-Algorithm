# AI/ML-Based Intelligent De-Smoking / De-Hazing System

Real-time CNN video dehazing pipeline for emergency-response scenarios
(fire/smoke-filled interiors), built around **AOD-Net** with an
end-to-end training pipeline, evaluation on SSIM/PSNR, a FastAPI
inference backend for image/video/live-stream requests, and
Docker deployment.

This matches and implements the project scope:
- Deep learning CNN for real-time video dehazing, improving visibility
  for emergency response.
- Dataset preprocessing/augmentation pipeline, trained/evaluated/optimized
  for high SSIM.
- End-to-end backend pipeline for real-time inference and multi-frame
  video ingestion.

---

## 1. Why AOD-Net

Classic haze-removal (Dark Channel Prior, etc.) estimates a transmission
map and atmospheric light separately, then inverts the physical haze
model — slow and brittle on dense smoke. **AOD-Net** collapses both
into a single learned variable `K(x)` and reconstructs the clean image
in one forward pass:

```
I(x) = J(x)·t(x) + A·(1 − t(x))      (atmospheric scattering model)
J(x) = K(x)·I(x) − K(x) + b          (AOD-Net's reformulation, learned end-to-end)
```

It has ~1,800 parameters, so it runs in real time (GPU: 100+ FPS at
480p; CPU: ~10–20 FPS at 480p) — important for a live emergency feed.
A heavier optional `unet` model (`models/unet_dehaze.py`) is included
for offline/higher-quality processing when real-time isn't required;
swap it in via `config.MODEL_NAME = "unet"` with no other code changes.

---

## 2. Project structure

```
smoke-dehazing-project/
├── config.py                  # all paths/hyperparameters in one place
├── models/
│   ├── aod_net.py              # AOD-Net (fast, real-time)
│   └── unet_dehaze.py          # optional heavier model
├── data/
│   └── prepare_dataset.py      # synthetic haze/smoke generator + real dataset layout
├── utils/
│   ├── dataset.py               # paired hazy/clear Dataset + augmentation
│   ├── metrics.py               # differentiable SSIM (used as loss) + PSNR
│   ├── common.py                 # checkpointing, tensor<->image helpers
│   └── onnx_export.py            # export for edge/embedded deployment
├── train.py                    # training loop (MSE + SSIM loss)
├── evaluate.py                 # PSNR/SSIM on test set
├── inference/
│   ├── image_dehaze.py          # single image
│   └── video_dehaze.py          # video file / webcam / RTSP, optional YOLOv8 object boxes
├── backend/
│   ├── app.py                    # FastAPI: /dehaze/image, /dehaze/video, /ws/stream
│   └── ws_client_demo.py         # demo client streaming a webcam to the backend
├── deployment/
│   ├── Dockerfile
│   └── docker-compose.yml
├── weights/                     # trained checkpoints land here
└── requirements.txt
```

---

## 3. Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

GPU is optional but strongly recommended for training (CPU-only inference
still works, just slower). `config.DEVICE` auto-detects CUDA.

---

## 4. Dataset

**Option A — real dataset (recommended for best accuracy):** download
[RESIDE](https://sites.google.com/view/reside-dehaze-datasets) (ITS =
indoor training set, closest to fire/smoke-in-a-building scenes; OTS =
outdoor). Arrange it as:

```
data/train/hazy/*.png    data/train/clear/*.png
data/val/hazy/*.png      data/val/clear/*.png
data/test/hazy/*.png     data/test/clear/*.png
```

`utils/dataset.py` matches a hazy file to its clear counterpart via
`strip_haze_suffix()` — edit that regex if RESIDE's naming
(`0001_0.9_0.16.jpg` → `0001.png`) doesn't match what you downloaded.

**Option B — synthesize training pairs** from your own clean
CCTV/bodycam footage of corridors, stairwells, rooms (so the model
specializes on the environments it'll actually see):

```bash
python data/prepare_dataset.py \
    --clean_dir data/raw_clean_images \
    --out_dir data/train \
    --n_variants 3
```

This applies the atmospheric scattering model plus a smoke-texture
overlay (uneven plumes, not uniform haze) at randomized densities.
Repeat with a different `--clean_dir` pointed at `data/val` and
`data/test` splits.

---

## 5. Train

```bash
python train.py --epochs 60 --batch_size 16 --model aod
```

- Loss = `MSE + 0.5·(1 − SSIM)` — the SSIM term is what the training
  directly optimizes for structural similarity, not just pixel error.
- Best (highest val SSIM) checkpoint → `weights/aod_net_best.pth`
- TensorBoard: `tensorboard --logdir runs/`
- Resume: `python train.py --resume weights/aod_net_last.pth`

## 6. Evaluate

```bash
python evaluate.py --checkpoint weights/aod_net_best.pth
```

Reports mean PSNR (dB) and SSIM on the held-out test set.

---

## 7. Inference

**Single image:**
```bash
python inference/image_dehaze.py --input samples/smoky_room.jpg --output out/clear_room.jpg
```

**Video / webcam / RTSP, with live object-detection boxes** (people,
doors, fire extinguishers etc. via YOLOv8, run on the *dehazed* frame
so detection quality benefits from the clean-up):
```bash
# recorded file -> saved output
python inference/video_dehaze.py --source samples/fire_corridor.mp4 --output out/clear_corridor.mp4 --detect

# live webcam / bodycam preview window
python inference/video_dehaze.py --source 0 --detect --display

# RTSP drone/CCTV feed
python inference/video_dehaze.py --source rtsp://192.168.1.50/stream --detect --display
```
`--detect` requires `pip install ultralytics` (already in
requirements.txt) and auto-downloads YOLOv8n weights on first run.

---

## 8. Backend (real-time inference API)

```bash
uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
```

- `GET /health` — liveness + which checkpoint/device is loaded
- `POST /dehaze/image` — multipart file upload → dehazed JPEG back
- `POST /dehaze/video` — multipart file upload → dehazed MP4 back
  (frame-by-frame ingestion internally)
- `WS /ws/stream` — real-time: client sends `{"frame": "<base64 jpeg>"}`
  per captured frame, server replies `{"frame": ..., "latency_ms": ...}`.
  This is the path a live bodycam/drone client should use.

Try it:
```bash
curl -X POST -F "file=@samples/smoky_room.jpg" http://localhost:8000/dehaze/image --output out/result.jpg

python backend/ws_client_demo.py --source 0     # webcam -> backend -> live display
```

Interactive API docs: `http://localhost:8000/docs` (FastAPI's built-in Swagger UI).

---

## 9. Deployment

**Docker:**
```bash
docker build -t smoke-dehazing -f deployment/Dockerfile .
docker run --gpus all -p 8000:8000 -v $(pwd)/weights:/app/weights smoke-dehazing
```

**docker-compose:**
```bash
cd deployment && docker-compose up --build
```

**Edge/embedded (Jetson, TensorRT, OpenVINO, mobile):** export to ONNX
first, since AOD-Net's small size makes it a good fit for on-device
inference (e.g. a helmet cam with local compute rather than round-tripping
to a server):
```bash
python utils/onnx_export.py --checkpoint weights/aod_net_best.pth --output weights/aod_net.onnx
```

---

## 10. Results (fill in after training)

| Model | Params | Val PSNR | Val SSIM | FPS (GPU, 480p) | FPS (CPU, 480p) |
|-------|-------:|---------:|---------:|-----------------:|------------------:|
| AOD-Net | ~1.8K | — | — | — | — |
| U-Net (base=32) | ~7.8M | — | — | — | — |

Run `evaluate.py` after training and paste the numbers here — this
table is what backs up the "optimized for high SSIM" resume bullet
with actual evidence.

---

## 11. Suggested next steps / extensions

- Fine-tune on real fire/smoke footage (synthetic haze ≠ real smoke
  turbulence/color) once you have or can source labeled clips.
- Swap YOLOv8n for a model fine-tuned on emergency-relevant classes
  (person, exit sign, fire extinguisher) instead of generic COCO classes.
- Add TensorRT conversion from the ONNX export for sub-10ms inference
  on Jetson-class edge devices.
- Add authentication + rate limiting to `backend/app.py` before any
  real-world deployment (currently CORS is wide open for local dev).
