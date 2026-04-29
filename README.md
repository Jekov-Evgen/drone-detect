# Drone Detection with YOLO11

A computer vision pipeline for detecting drones in video using the [Anti-UAV-RGBT dataset](https://anti-uav.github.io/) and YOLO11 (Ultralytics).

## Overview

The pipeline consists of three stages:

1. **Dataset preparation** — extract frames from Anti-UAV-RGBT videos and convert annotations to YOLO format
2. **Model training** — fine-tune YOLO11s on the prepared dataset
3. **Inference** — run the trained model on a video and save annotated output

## Dataset

The project uses the **Anti-UAV-RGBT** dataset, which contains paired RGB (visible) and infrared video sequences of drones captured in various conditions. Each sequence includes:
- `visible.mp4` / `infrared.mp4` — video footage
- `visible.json` / `infrared.json` — frame-level annotations with bounding boxes (`[cx, cy, w, h]` in pixels) and presence flags (`exist`)

| Split | Sequences |
|-------|-----------|
| Train | 44 (90% train / 10% val split) |
| Test  | 91 |

The dataset covers challenging scenarios: fast motion (FM), scale variation (SV), low resolution (LR), thermal crossover (TC), occlusion (OC), out-of-view (OV), and low illumination (LI).

Only the **visible** modality is used for training by default.

## Project Structure

```
drone-detect/
├── data/
│   ├── Anti-UAV-RGBT/          # Raw dataset
│   │   ├── train/              # Training sequences (video + JSON annotations)
│   │   ├── test/               # Test sequences
│   │   ├── label_new/          # Sequence-level attribute labels
│   │   └── framecut.py         # Utility: extract frames from videos to JPEG
│   └── yolo_dataset/           # Prepared YOLO dataset (generated)
│       ├── images/{train,val,test}/
│       ├── labels/{train,val,test}/
│       └── data.yaml
├── utility/
│   └── prepare_drone_clear.py  # Dataset preparation script
├── YOLO/
│   ├── train_model.py          # Training script
│   └── test_model.py           # Inference script
├── yolo11s.pt                  # Pre-trained YOLO11s base weights
└── result.mp4                  # Sample inference output
```

## Requirements

```bash
pip install ultralytics opencv-python tqdm
```

A CUDA-capable GPU is recommended for training. The training script is configured for GPU but can be switched to CPU by changing `DEVICE = "cpu"` in [YOLO/train_model.py](YOLO/train_model.py).

## Usage

### 1. Prepare the dataset

```bash
python utility/prepare_drone_clear.py
```

This script:
- Extracts every 5th frame from all visible-modality videos (`FRAME_STRIDE = 5`)
- Converts bounding boxes to normalized YOLO format (`class cx cy w h`)
- Saves hard-negative frames (no drone) as empty label files
- Splits training sequences into train/val (90/10) with a fixed random seed
- Generates `data/yolo_dataset/data.yaml`

Key configuration options in the script:

| Variable | Default | Description |
|----------|---------|-------------|
| `MODALITIES` | `["visible"]` | Which modalities to use |
| `FRAME_STRIDE` | `5` | Sample every N-th frame |
| `INCLUDE_HARD_NEGATIVES` | `True` | Include frames with no drone |
| `VAL_RATIO` | `0.1` | Fraction of train sequences used for validation |
| `MIN_BOX_PX` | `4` | Minimum bounding box size in pixels |

### 2. Train the model

```bash
python YOLO/train_model.py
```

Training configuration ([YOLO/train_model.py](YOLO/train_model.py)):

| Parameter | Value | Notes |
|-----------|-------|-------|
| Base model | `yolo11s.pt` | YOLO11 small |
| Epochs | 15 | With early stopping (patience=7) |
| Image size | 640 | |
| Batch size | 8 | Memory-safe setting |
| Device | CUDA | Change to `"cpu"` if needed |
| Workers | 0 | Avoids multiprocessing memory issues |

Trained weights are saved to `YOLO/models/drone_yolo11s_safe_best.pt` and `drone_yolo11s_safe_last.pt`.

### 3. Run inference

```bash
python YOLO/test_model.py
```

Runs the trained model on the input video and writes annotated frames to `result.mp4`.

Inference settings ([YOLO/test_model.py](YOLO/test_model.py)):

| Parameter | Value |
|-----------|-------|
| Confidence threshold | 0.05 |
| Image size | 832 |
| Class | 0 (drone) |

## Notes

- Update the hardcoded paths at the top of each script to match your local setup before running.
- The `framecut.py` utility in `data/Anti-UAV-RGBT/` can be used to extract all frames from both modalities as JPEG files if needed.
