<div align="center">

# 🛸 Drone Detection with YOLO11

**An end-to-end computer-vision pipeline that finds small, fast drones in video.**

It turns the Anti-UAV-RGBT benchmark into a YOLO dataset, fine-tunes YOLO11s, and writes annotated video.

<p>
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Ultralytics-YOLO11s-111F68?style=for-the-badge" alt="YOLO11s">
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/Dataset-Anti--UAV--RGBT-555?style=for-the-badge" alt="Anti-UAV-RGBT">
</p>

</div>

---

## Why this is hard

Drones in the wild are a tough detection target:

- **Tiny objects.** Often only a few pixels across against a large sky or a cluttered background.
- **Fast motion.** Blur and sudden changes in position between frames.
- **Scale variation.** The same drone can be close up in one shot and a speck in the next.
- **Occlusion and out-of-view.** Trees, buildings, and the drone leaving the frame.
- **Low light and low resolution.** Dusk footage and compressed video.

The Anti-UAV-RGBT dataset labels all of these attributes (FM, SV, LR, OC, OV, LI, TC), which makes it a realistic benchmark.

## Pipeline

```mermaid
flowchart LR
    A["🎞️ Anti-UAV-RGBT<br/>visible.mp4 + visible.json"] --> B["prepare_drone_clear.py<br/>every 5th frame<br/>bbox → YOLO format<br/>hard negatives kept"]
    B --> C[("yolo_dataset/<br/>train · val · test<br/>data.yaml")]
    C --> D["train_model.py<br/>fine-tune YOLO11s<br/>640 px · 15 epochs"]
    D --> E["best.pt"]
    E --> F["test_model.py<br/>frame-by-frame inference<br/>832 px · conf 0.05"]
    F --> G["🎬 result.mp4<br/>annotated video"]
```

## Dataset

[**Anti-UAV-RGBT**](https://anti-uav.github.io/) pairs RGB and infrared video sequences, each with per-frame annotations:

| File | Content |
|---|---|
| `visible.mp4` / `infrared.mp4` | Video footage |
| `visible.json` / `infrared.json` | `gt_rect` → bounding boxes in pixels, `exist` → 0/1 presence flag |

| Split | Sequences | How it's used |
|---|---|---|
| Train | 44 | Split at the sequence level into **90% train / 10% val** (seed 42) |
| Test | 91 | Held out |

Only the **visible (RGB)** modality is used by default, and infrared can be added with one config line.

### Preparation details

Training samples labelled by the data-prep script (mosaic-augmented batches):

<p align="center">
  <img src="YOLO/runs/drone_yolo11s_v1/train_batch0.jpg" width="49%" alt="Training batch with drone boxes">
  <img src="YOLO/runs/drone_yolo11s_v1/labels.jpg" width="49%" alt="Label distribution">
</p>

What `utility/prepare_drone_clear.py` does:

- **Splits by sequence, not by frame.** Neighbouring frames are nearly identical, so splitting by frame would leak validation data into training.
- **Samples frames with a stride** (`FRAME_STRIDE = 5`) to cut redundancy while still covering every sequence.
- **Keeps hard negatives.** Frames with no drone are saved with empty label files, which teaches the model not to fire on birds, clouds and noise.
- **Filters tiny boxes.** Boxes smaller than `MIN_BOX_PX = 4` are dropped because they're mostly annotation noise.
- **Normalises and clips coordinates** to `[0, 1]` and writes `data.yaml` automatically.

| Variable | Default | Description |
|---|---|---|
| `MODALITIES` | `["visible"]` | Which modalities to use (`"infrared"` is available) |
| `FRAME_STRIDE` | `5` | Keep every N-th frame |
| `INCLUDE_HARD_NEGATIVES` | `True` | Keep frames with no drone |
| `VAL_RATIO` | `0.1` | Fraction of train sequences used for validation |
| `MIN_BOX_PX` | `4` | Minimum box side in pixels |
| `RANDOM_SEED` | `42` | Makes the split reproducible |

## Training

`YOLO/train_model.py` fine-tunes **YOLO11s** from COCO-pretrained weights. It is set up to run on a consumer GPU without running out of memory.

| Group | Setting | Value |
|---|---|---|
| Schedule | epochs / patience | 15 / 7 (early stopping) |
| | image size / batch | 640 / 8 |
| Optimiser | `lr0` → `lrf` | 0.005 → 0.01, 2 warm-up epochs |
| Augmentation | mosaic | 1.0, turned off for the last 3 epochs (`close_mosaic`) |
| | scale / rotation | ±70% / ±5° |
| | flips | horizontal 0.5, vertical 0 (drones keep their orientation relative to the sky) |
| | HSV | h 0.015 · s 0.5 · v 0.4 (robust to lighting) |
| | mixup | 0 (blending would hide tiny objects) |
| Memory | workers / cache / AMP | 0 / off / off |

Weights are copied to `YOLO/models/drone_yolo11s_safe_{best,last}.pt`, with checkpoints saved every 5 epochs.

> Two earlier experiments are kept in `YOLO/runs/` for reference: `drone_yolo11s_v1` and `drone_yolo11s_15ep` (Apple Silicon `mps`, batch 32).

## Inference

`YOLO/test_model.py` reads a video frame by frame, runs the detector and writes `result.mp4` with the boxes drawn on.

| Setting | Value | Why |
|---|---|---|
| `imgsz` | **832** | Higher than the 640 used in training, which helps with tiny distant drones |
| `conf` | **0.05** | A low threshold favours recall, since missing a drone costs more than a false alarm |
| `classes` | `[0]` | drone |

## Quick start

```bash
git clone https://github.com/Jekov-Evgen/drone-detect.git
cd drone-detect

python3.11 -m venv .venv && source .venv/bin/activate
pip install ultralytics opencv-python tqdm
```

1. **Get the data.** Download Anti-UAV-RGBT and put it in `data/Anti-UAV-RGBT/{train,test}/`.
2. **Set the paths.** Each script has hardcoded absolute paths in its `CONFIG` block (`SRC_ROOT`, `DST_ROOT`, `DATA_YAML`, `MODEL_PATH`, `VIDEO_PATH`). Change them to match your machine.
3. **Run the pipeline:**

```bash
python utility/prepare_drone_clear.py   # build yolo_dataset/ + data.yaml
python YOLO/train_model.py              # fine-tune YOLO11s
python YOLO/test_model.py               # annotate a video → result.mp4
```

No GPU? Set `DEVICE = "cpu"` in `train_model.py`, or `"mps"` on Apple Silicon.

To evaluate on the held-out test split:

```bash
yolo val model=YOLO/models/drone_yolo11s_safe_best.pt data=data/yolo_dataset/data.yaml split=test imgsz=832
```

## Project structure

```text
drone-detect/
├── utility/
│   └── prepare_drone_clear.py   # Anti-UAV-RGBT → YOLO dataset (+ val split, hard negatives)
├── YOLO/
│   ├── train_model.py           # Fine-tuning config
│   ├── test_model.py            # Video inference → result.mp4
│   ├── yolo11s.pt               # Pretrained base weights
│   └── runs/                    # Training artefacts (args, label plots, sample batches)
└── data/                        # (git-ignored) raw dataset + generated yolo_dataset/
```

## Roadmap

- [ ] Fuse RGB and infrared (early fusion or two-stream) for night and thermal-crossover scenes
- [ ] Add a tracker (ByteTrack / BoT-SORT) for steadier boxes and drone IDs
- [ ] Use SAHI / tiled inference for very small targets in high-resolution footage
- [ ] Report mAP for each Anti-UAV attribute (FM / SV / LR / OC …)
- [ ] Export to ONNX / TensorRT for real-time use on edge devices
- [ ] Move the hardcoded paths into CLI arguments or a YAML config

## Acknowledgements

- [Anti-UAV](https://anti-uav.github.io/) benchmark authors
- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics)
