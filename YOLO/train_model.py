"""
train_model_fixed.py

Memory-safe YOLO11 training (CPU-friendly)
"""

import shutil
from pathlib import Path

from ultralytics import YOLO

# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
DATA_YAML = Path("/home/evgen/Desktop/Programming/drone-detect/data/yolo_dataset/data.yaml")

BASE_MODEL = "yolo11s.pt"

OUTPUT_DIR   = Path("/home/evgen/Desktop/Programming/DroneDetected/YOLO/runs")
RUN_NAME     = "drone_yolo11s_safe"
SAVED_MODELS = Path("/home/evgen/Desktop/Programming/DroneDetected/YOLO/models")

# 🔧 MEMORY-SAFE SETTINGS
EPOCHS      = 15
IMG_SIZE    = 640
BATCH_SIZE  = 8      # 🔥 reduced from 32
PATIENCE    = 7

# Learning rate
LR0           = 0.005
LRF           = 0.01
WARMUP_EPOCHS = 2

# Augmentation (kept but controlled)
MOSAIC       = 1.0
CLOSE_MOSAIC = 3
MIXUP        = 0.0
DEGREES      = 5.0
SCALE        = 0.7
FLIPLR       = 0.5
FLIPUD       = 0.0
HSV_H        = 0.015
HSV_S        = 0.5
HSV_V        = 0.4

# Hardware
DEVICE  = "cuda"
WORKERS = 0   # 🔥 critical fix

# ──────────────────────────────────────────────


def main():
    assert DATA_YAML.exists(), f"data.yaml not found: {DATA_YAML}"

    model = YOLO(BASE_MODEL)

    print(f"Base model : {BASE_MODEL}")
    print(f"Dataset    : {DATA_YAML}")
    print(f"Output     : {OUTPUT_DIR / RUN_NAME}")
    print()

    model.train(
        data=str(DATA_YAML),

        # Training
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        patience=PATIENCE,

        # LR
        lr0=LR0,
        lrf=LRF,
        warmup_epochs=WARMUP_EPOCHS,

        # Augmentation
        mosaic=MOSAIC,
        close_mosaic=CLOSE_MOSAIC,
        mixup=MIXUP,
        degrees=DEGREES,
        scale=SCALE,
        fliplr=FLIPLR,
        flipud=FLIPUD,
        hsv_h=HSV_H,
        hsv_s=HSV_S,
        hsv_v=HSV_V,

        # Output
        project=str(OUTPUT_DIR),
        name=RUN_NAME,
        exist_ok=True,

        # 🔥 MEMORY FIXES
        device=DEVICE,
        workers=WORKERS,
        cache=False,
        amp=False,          # safer on CPU

        # Logging
        plots=True,
        save=True,
        save_period=5,
        val=True,
    )

    # Save models
    SAVED_MODELS.mkdir(parents=True, exist_ok=True)
    weights_dir = OUTPUT_DIR / RUN_NAME / "weights"

    for pt_name in ("best.pt", "last.pt"):
        src = weights_dir / pt_name
        if src.exists():
            dst = SAVED_MODELS / f"{RUN_NAME}_{pt_name}"
            shutil.copy2(src, dst)
            print(f"Saved: {dst}")


if __name__ == "__main__":
    main()