"""
Central configuration. Edit these values instead of hunting through
scripts. Every script (train.py, evaluate.py, inference/*, backend/app.py)
imports from here.
"""

import os
import torch

# ---------------------------------------------------------------- paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

TRAIN_HAZY_DIR = os.path.join(DATA_DIR, "train", "hazy")
TRAIN_CLEAR_DIR = os.path.join(DATA_DIR, "train", "clear")
VAL_HAZY_DIR = os.path.join(DATA_DIR, "val", "hazy")
VAL_CLEAR_DIR = os.path.join(DATA_DIR, "val", "clear")
TEST_HAZY_DIR = os.path.join(DATA_DIR, "test", "hazy")
TEST_CLEAR_DIR = os.path.join(DATA_DIR, "test", "clear")

WEIGHTS_DIR = os.path.join(PROJECT_ROOT, "weights")
CHECKPOINT_PATH = os.path.join(WEIGHTS_DIR, "aod_net_best.pth")
LAST_CHECKPOINT_PATH = os.path.join(WEIGHTS_DIR, "aod_net_last.pth")
ONNX_EXPORT_PATH = os.path.join(WEIGHTS_DIR, "aod_net.onnx")

LOG_DIR = os.path.join(PROJECT_ROOT, "runs")

# ---------------------------------------------------------------- model
MODEL_NAME = "aod"          # "aod" (fast, real-time) or "unet" (heavier, higher SSIM)
IMAGE_SIZE = 480            # training crop / resize size (px)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------- training
BATCH_SIZE = 16
NUM_EPOCHS = 60
LEARNING_RATE = 1e-3
LR_STEP_SIZE = 20           # halve LR every N epochs
LR_GAMMA = 0.5
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 4
GRAD_CLIP_NORM = 0.1

# Loss weights: total = MSE_WEIGHT * MSE + SSIM_WEIGHT * (1 - SSIM)
MSE_WEIGHT = 1.0
SSIM_WEIGHT = 0.5

SEED = 42

# ---------------------------------------------------------------- inference / deployment
CONF_DETECT = 0.35          # YOLO confidence threshold when object detection is enabled
VIDEO_OUTPUT_FPS = None     # None -> keep source FPS
MAX_STREAM_WIDTH = 640      # frames are resized to this width before inference for real-time speed

os.makedirs(WEIGHTS_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
