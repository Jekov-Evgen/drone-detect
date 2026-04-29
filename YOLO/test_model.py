from pathlib import Path
from ultralytics import YOLO
import cv2

MODEL_PATH = Path("/home/evgen/Desktop/Programming/DroneDetected/YOLO/models/drone_yolo11s_safe_best.pt")
VIDEO_PATH = Path("/home/evgen/Desktop/Programming/drone-detect/YOLO/202723-918779965.mp4")

def main():
    model = YOLO(MODEL_PATH)

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        print("❌ Cannot open video")
        return

    # video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out = cv2.VideoWriter(
        "result.mp4",
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    frame_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # YOLO inference
        results = model.predict(
            source=frame,
            conf=0.05,
            imgsz=832,
            classes=[0],   # drone class
            verbose=False
        )

        annotated_frame = results[0].plot()

        out.write(annotated_frame)

        frame_id += 1

        if frame_id % 30 == 0:
            print(f"Processed {frame_id} frames")

    cap.release()
    out.release()

    print("✅ Saved video: result.mp4")

if __name__ == "__main__":
    main()