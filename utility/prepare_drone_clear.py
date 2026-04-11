"""
prepare_drone_clear.py

Converts Anti-UAV-RGBT dataset to YOLO detection format.

Source annotation format: [cx, cy, w, h] in pixels
YOLO label format:        class_id  cx/W  cy/H  w/W  h/H  (normalized 0-1)

Output structure:
  yolo_dataset/
    data.yaml
    images/
      train/  val/  test/
    labels/
      train/  val/  test/

Class mapping:
  0 = drone
"""

import json
from pathlib import Path

import cv2
from tqdm import tqdm

# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
SRC_ROOT = Path("/Users/evgen/PycharmProjects/DroneDetected/data/Anti-UAV-RGBT")
DST_ROOT = Path("/Users/evgen/PycharmProjects/DroneDetected/data/yolo_dataset")

# Which video modality to extract: "visible", "infrared", or ["visible", "infrared"]
# Use "visible" for standard RGB YOLO fine-tuning.
# Use ["visible", "infrared"] to get both streams as separate images.
MODALITIES = ["visible"]

# Sample every Nth frame. Consecutive frames in tracking video are near-identical.
# stride=5 → ~200 frames per 1000-frame sequence (25 fps → every 0.2 sec)
FRAME_STRIDE = 5

# Include frames where exist=0 (drone not visible) as hard negatives (empty label).
INCLUDE_HARD_NEGATIVES = True

# Minimum bbox size in pixels to include (filters out annotation noise)
MIN_BOX_PX = 4

# Train/val/test come from Anti-UAV-RGBT directory splits — do NOT shuffle
# sequences across splits to avoid temporal data leakage.
SPLITS = ["train", "val", "test"]

CLASS_NAMES = ["drone"]
# ──────────────────────────────────────────────


def get_video_dimensions(video_path: Path) -> tuple[int, int]:
    """Returns (width, height) of the first frame."""
    cap = cv2.VideoCapture(str(video_path))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return w, h


def to_yolo_label(cx_px, cy_px, w_px, h_px, img_w, img_h) -> str | None:
    """
    Converts pixel-space [cx, cy, w, h] to normalized YOLO format.
    Returns None if the box is invalid.
    """
    if w_px < MIN_BOX_PX or h_px < MIN_BOX_PX:
        return None

    cx = cx_px / img_w
    cy = cy_px / img_h
    w  = w_px  / img_w
    h  = h_px  / img_h

    # Clamp to [0, 1] in case of annotation overflow
    cx = max(0.0, min(1.0, cx))
    cy = max(0.0, min(1.0, cy))
    w  = max(0.0, min(1.0, w))
    h  = max(0.0, min(1.0, h))

    if w == 0 or h == 0:
        return None

    return f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def process_sequence(seq_dir: Path, modality: str,
                     img_out: Path, lbl_out: Path, stats: dict) -> None:
    video_path = seq_dir / f"{modality}.mp4"
    json_path  = seq_dir / f"{modality}.json"

    if not video_path.exists() or not json_path.exists():
        return

    with open(json_path) as f:
        ann = json.load(f)

    exist   = ann["exist"]       # list[int], 1 = drone present
    gt_rect = ann["gt_rect"]     # list[[cx, cy, w, h]] in pixels

    img_w, img_h = get_video_dimensions(video_path)
    if img_w == 0 or img_h == 0:
        print(f"  [WARN] Could not read dimensions: {video_path}")
        return

    cap = cv2.VideoCapture(str(video_path))
    seq_name = seq_dir.name
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % FRAME_STRIDE == 0:
            is_present = exist[frame_idx] if frame_idx < len(exist) else 0
            bbox       = gt_rect[frame_idx] if frame_idx < len(gt_rect) else [0, 0, 0, 0]

            if not is_present and not INCLUDE_HARD_NEGATIVES:
                frame_idx += 1
                continue

            fname = f"{modality}_{seq_name}_f{frame_idx:04d}"
            img_file = img_out / f"{fname}.jpg"
            lbl_file = lbl_out / f"{fname}.txt"

            cv2.imwrite(str(img_file), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])

            if is_present:
                cx, cy, w, h = bbox
                label = to_yolo_label(cx, cy, w, h, img_w, img_h)
                if label:
                    lbl_file.write_text(label)
                    stats["labeled"] += 1
                else:
                    lbl_file.write_text("")   # bad annotation → treat as negative
                    stats["skipped_bad_bbox"] += 1
            else:
                lbl_file.write_text("")       # hard negative
                stats["hard_negatives"] += 1

            stats["total"] += 1

        frame_idx += 1

    cap.release()


def write_data_yaml(dst: Path, modalities: list[str]) -> None:
    yaml_path = dst / "data.yaml"
    content = f"""\
path: {dst.resolve()}
train: images/train
val:   images/val
test:  images/test

nc: {len(CLASS_NAMES)}
names: {CLASS_NAMES}

# Source: Anti-UAV-RGBT
# Modalities used: {modalities}
# Frame stride: {FRAME_STRIDE}
# Hard negatives included: {INCLUDE_HARD_NEGATIVES}
"""
    yaml_path.write_text(content)
    print(f"Saved: {yaml_path}")


def main():
    print(f"Source : {SRC_ROOT}")
    print(f"Output : {DST_ROOT}")
    print(f"Modalities : {MODALITIES}")
    print(f"Frame stride: {FRAME_STRIDE}")
    print()

    for split in SPLITS:
        (DST_ROOT / "images" / split).mkdir(parents=True, exist_ok=True)
        (DST_ROOT / "labels" / split).mkdir(parents=True, exist_ok=True)

    total_stats = {"total": 0, "labeled": 0, "hard_negatives": 0, "skipped_bad_bbox": 0}

    for split in SPLITS:
        split_dir = SRC_ROOT / split
        if not split_dir.exists():
            print(f"[SKIP] {split_dir} not found")
            continue

        sequences = sorted([d for d in split_dir.iterdir() if d.is_dir()])
        print(f"\n── {split.upper()} ({len(sequences)} sequences) ──")

        img_out = DST_ROOT / "images" / split
        lbl_out = DST_ROOT / "labels" / split
        split_stats = {"total": 0, "labeled": 0, "hard_negatives": 0, "skipped_bad_bbox": 0}

        for seq_dir in tqdm(sequences, desc=split, unit="seq"):
            for modality in MODALITIES:
                process_sequence(seq_dir, modality, img_out, lbl_out, split_stats)

        for k in total_stats:
            total_stats[k] += split_stats[k]

        print(f"  Frames saved   : {split_stats['total']:,}")
        print(f"  With drone bbox: {split_stats['labeled']:,}")
        print(f"  Hard negatives : {split_stats['hard_negatives']:,}")
        if split_stats["skipped_bad_bbox"]:
            print(f"  Skipped (bad bbox): {split_stats['skipped_bad_bbox']:,}")

    write_data_yaml(DST_ROOT, MODALITIES)

    print("\n══ TOTAL ══")
    print(f"  Frames : {total_stats['total']:,}")
    print(f"  Labeled: {total_stats['labeled']:,}")
    print(f"  Hard negatives: {total_stats['hard_negatives']:,}")
    print(f"\nDone → {DST_ROOT}")


if __name__ == "__main__":
    main()