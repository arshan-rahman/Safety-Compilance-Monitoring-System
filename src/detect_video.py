
from pathlib import Path
from collections import Counter
import argparse

from ultralytics import YOLO

# Project directories
ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "best.pt"
INPUT_DIR = ROOT / "videos" / "input"
OUTPUT_DIR = ROOT / "videos" / "output"


def detect_video(video_path, confidence=0.25):

    # Check required files
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    if not video_path.exists():
        raise FileNotFoundError(
            f"Video not found: {video_path}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load trained PPE model
    model = YOLO(str(MODEL_PATH))

    print("PPE model loaded successfully!")
    print("Processing:", video_path.name)

    total_frames = 0
    detections = Counter()

    # Process video frame by frame
    results = model.predict(
        source=str(video_path),
        conf=confidence,
        imgsz=640,
        save=True,
        stream=True,
        project=str(OUTPUT_DIR),
        name="processed",
        exist_ok=True,
        verbose=False
    )

    for result in results:

        total_frames += 1

        # Count detected classes
        if result.boxes is not None:
            for class_id in result.boxes.cls.tolist():
                class_name = model.names[int(class_id)]
                detections[class_name] += 1

        if total_frames % 100 == 0:
            print(f"Processed {total_frames} frames")

    print("\nVIDEO PROCESSING COMPLETED")
    print("Total frames:", total_frames)

    print("\nDetection counts across frames:")
    for class_name, count in detections.items():
        print(f"{class_name}: {count}")

    print("\nCheck output folder:", OUTPUT_DIR / "processed")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="PPE Safety Video Detector"
    )

    parser.add_argument(
        "--video",
        required=True,
        help="Path to input video"
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Detection confidence threshold"
    )

    args = parser.parse_args()

    detect_video(Path(args.video), args.conf)
