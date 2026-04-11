"""
train_model.py

Fine-tunes YOLO11 on the Anti-UAV-RGBT drone dataset.
Dataset: /Users/evgen/PycharmProjects/DroneDetected/data/yolo_dataset
  - 1 class: drone
  - Includes hard negatives (frames where drone is not visible)
  - Source: RGB (visible) frames, stride=5

Before running:
  pip install ultralytics tqdm

Usage:
  python YOLO/train_model.py
"""

import shutil
from pathlib import Path

from ultralytics import YOLO

# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
DATA_YAML = Path("/Users/evgen/PycharmProjects/DroneDetected/data/yolo_dataset/data.yaml")

# YOLO11 weights. Options (larger = more accurate but slower):
#   yolo11n.pt  yolo11s.pt  yolo11m.pt  yolo11l.pt  yolo11x.pt
# yolo11s — хороший баланс для маленьких объектов (дроны в небе)
BASE_MODEL = "yolo11s.pt"

OUTPUT_DIR   = Path("/Users/evgen/PycharmProjects/DroneDetected/YOLO/runs")
RUN_NAME     = "drone_yolo11s_15ep"
SAVED_MODELS = Path("/Users/evgen/PycharmProjects/DroneDetected/YOLO/models")

# ── Обучение ──────────────────────────────────
EPOCHS      = 15
IMG_SIZE    = 640
BATCH_SIZE  = 32    # Больший батч = меньше итераций за эпоху = быстрее
PATIENCE    = 7     # Early stopping относительно 15 эпох

# ── Learning rate ─────────────────────────────
LR0           = 0.005
LRF           = 0.01
WARMUP_EPOCHS = 2   # Короткий прогрев под 15 эпох

# ── Аугментация ───────────────────────────────
# Оставляем только то что даёт реальный прирост качества за малое число эпох
MOSAIC       = 1.0  # Главная аугментация для мелких объектов — оставляем
CLOSE_MOSAIC = 3    # Отключить mosaic за последние 3 эпохи для стабилизации сходимости
MIXUP        = 0.0  # Убираем — за 15 эпох только мешает сходимости
DEGREES      = 5.0
SCALE        = 0.7
FLIPLR       = 0.5
FLIPUD       = 0.0
HSV_H        = 0.015
HSV_S        = 0.5
HSV_V        = 0.4

# ── Железо и скорость ─────────────────────────
DEVICE  = "mps"   # "mps" — Apple Silicon, "cuda" — NVIDIA, "cpu" — без GPU
WORKERS = 8       # Больше воркеров = данные грузятся параллельно быстрее
# ──────────────────────────────────────────────


def main():
    assert DATA_YAML.exists(), (
        f"data.yaml not found: {DATA_YAML}\n"
        "Run utility/prepare_drone_clear.py first."
    )

    model = YOLO(BASE_MODEL)
    print(f"Base model : {BASE_MODEL}")
    print(f"Dataset    : {DATA_YAML}")
    print(f"Output     : {OUTPUT_DIR / RUN_NAME}")
    print()

    model.train(
        data    = str(DATA_YAML),
        epochs  = EPOCHS,
        imgsz   = IMG_SIZE,
        batch   = BATCH_SIZE,
        patience= PATIENCE,

        # Learning rate
        lr0           = LR0,
        lrf           = LRF,
        warmup_epochs = WARMUP_EPOCHS,

        # Augmentation
        mosaic       = MOSAIC,
        close_mosaic = CLOSE_MOSAIC,
        mixup        = MIXUP,
        degrees      = DEGREES,
        scale        = SCALE,
        fliplr       = FLIPLR,
        flipud       = FLIPUD,
        hsv_h        = HSV_H,
        hsv_s        = HSV_S,
        hsv_v        = HSV_V,

        # Output
        project  = str(OUTPUT_DIR),
        name     = RUN_NAME,
        exist_ok = True,

        # Hardware и скорость
        device  = DEVICE,
        workers = WORKERS,
        amp     = True,     # Mixed precision (FP16) — быстрее на mps/cuda

        # Логирование
        plots       = True,
        save        = True,
        save_period = 5,    # Checkpoint каждые 5 эпох из 15
        val         = True,
    )

    # Копируем best.pt и last.pt в models/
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