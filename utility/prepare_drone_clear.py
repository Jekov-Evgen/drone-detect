import json
import random
from pathlib import Path

import cv2
from tqdm import tqdm

# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
SRC_ROOT = Path("/home/evgen/Desktop/Programming/drone-detect/data/Anti-UAV-RGBT")
DST_ROOT = Path("/home/evgen/Desktop/Programming/drone-detect/data/yolo_dataset")

MODALITIES = ["visible"]
FRAME_STRIDE = 5
INCLUDE_HARD_NEGATIVES = True
MIN_BOX_PX = 4

# 🔥 NEW: validation split ratio (from TRAIN sequences)
VAL_RATIO = 0.1
RANDOM_SEED = 42

CLASS_NAMES = ["drone"]
# ──────────────────────────────────────────────


def get_video_dimensions(video_path: Path):
    cap = cv2.VideoCapture(str(video_path))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return w, h


def to_yolo_label(cx_px, cy_px, w_px, h_px, img_w, img_h):
    if w_px < MIN_BOX_PX or h_px < MIN_BOX_PX:
        return None

    cx = cx_px / img_w
    cy = cy_px / img_h
    w = w_px / img_w
    h = h_px / img_h

    cx = max(0.0, min(1.0, cx))
    cy = max(0.0, min(1.0, cy))
    w = max(0.0, min(1.0, w))
    h = max(0.0, min(1.0, h))

    if w == 0 or h == 0:
        return None

    return f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def process_sequence(seq_dir, modality, img_out, lbl_out, stats):
    video_path = seq_dir / f"{modality}.mp4"
    json_path = seq_dir / f"{modality}.json"

    if not video_path.exists() or not json_path.exists():
        return

    with open(json_path) as f:
        ann = json.load(f)

    exist = ann["exist"]
    gt_rect = ann["gt_rect"]

    img_w, img_h = get_video_dimensions(video_path)
    if img_w == 0 or img_h == 0:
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
            bbox = gt_rect[frame_idx] if frame_idx < len(gt_rect) else [0, 0, 0, 0]

            if not is_present and not INCLUDE_HARD_NEGATIVES:
                frame_idx += 1
                continue

            fname = f"{modality}_{seq_name}_f{frame_idx:04d}"
            img_file = img_out / f"{fname}.jpg"
            lbl_file = lbl_out / f"{fname}.txt"

            cv2.imwrite(str(img_file), frame)

            if is_present:
                cx, cy, w, h = bbox
                label = to_yolo_label(cx, cy, w, h, img_w, img_h)
                if label:
                    lbl_file.write_text(label)
                    stats["labeled"] += 1
                else:
                    lbl_file.write_text("")
            else:
                lbl_file.write_text("")
                stats["hard_negatives"] += 1

            stats["total"] += 1

        frame_idx += 1

    cap.release()


def write_data_yaml(dst):
    yaml_path = dst / "data.yaml"
    yaml_path.write_text(f"""\
path: {dst.resolve()}
train: images/train
val: images/val
test: images/test

nc: {len(CLASS_NAMES)}
names: {CLASS_NAMES}
""")
    print(f"Saved: {yaml_path}")


def split_sequences(train_dir):
    sequences = sorted([d for d in train_dir.iterdir() if d.is_dir()])
    random.seed(RANDOM_SEED)
    random.shuffle(sequences)

    val_count = int(len(sequences) * VAL_RATIO)
    val_seqs = set(sequences[:val_count])
    train_seqs = set(sequences[val_count:])

    return train_seqs, val_seqs


def main():
    print("Preparing dataset with automatic val split...\n")

    # Create output dirs
    for split in ["train", "val", "test"]:
        (DST_ROOT / "images" / split).mkdir(parents=True, exist_ok=True)
        (DST_ROOT / "labels" / split).mkdir(parents=True, exist_ok=True)

    # 🔥 Split TRAIN sequences into train/val
    train_src = SRC_ROOT / "train"
    train_seqs, val_seqs = split_sequences(train_src)

    print(f"Train sequences: {len(train_seqs)}")
    print(f"Val sequences  : {len(val_seqs)}")

    # Process TRAIN + VAL
    for seq_dir in tqdm(train_src.iterdir(), desc="train/val"):
        if not seq_dir.is_dir():
            continue

        split = "val" if seq_dir in val_seqs else "train"

        for modality in MODALITIES:
            process_sequence(
                seq_dir,
                modality,
                DST_ROOT / "images" / split,
                DST_ROOT / "labels" / split,
                {"total": 0, "labeled": 0, "hard_negatives": 0}
            )

    # Process TEST (unchanged)
    test_src = SRC_ROOT / "test"
    if test_src.exists():
        for seq_dir in tqdm(test_src.iterdir(), desc="test"):
            if not seq_dir.is_dir():
                continue

            for modality in MODALITIES:
                process_sequence(
                    seq_dir,
                    modality,
                    DST_ROOT / "images" / "test",
                    DST_ROOT / "labels" / "test",
                    {"total": 0, "labeled": 0, "hard_negatives": 0}
                )

    write_data_yaml(DST_ROOT)

    print("\n✅ Done.")


if __name__ == "__main__":
    main()