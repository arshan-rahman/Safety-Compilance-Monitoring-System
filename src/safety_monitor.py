
from pathlib import Path
import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "best.pt"
INPUT_VIDEO = ROOT / "videos" / "input" / "construction_site.mp4"
OUTPUT_VIDEO = ROOT / "videos" / "output" / "tracked_workers.mp4"


def track_workers():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not INPUT_VIDEO.exists():
        raise FileNotFoundError(f"Video not found: {INPUT_VIDEO}")

    OUTPUT_VIDEO.parent.mkdir(parents=True, exist_ok=True)

    # Load trained PPE model
    model = YOLO(str(MODEL_PATH))

    cap = cv2.VideoCapture(str(INPUT_VIDEO))

    if not cap.isOpened():
        raise RuntimeError("Could not open input video")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0:
        fps = 25

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(OUTPUT_VIDEO),
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create output video")

    frame_count = 0
    tracked_ids = set()

    print("Starting worker tracking...")

    while True:

        success, frame = cap.read()

        if not success:
            break

        # Detect and track objects
        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=0.25,
            verbose=False
        )

        result = results[0]

        # Collect worker tracking IDs
        if result.boxes is not None and result.boxes.id is not None:

            class_ids = result.boxes.cls.int().tolist()
            track_ids = result.boxes.id.int().tolist()

            for class_id, track_id in zip(class_ids, track_ids):

                class_name = model.names[class_id].lower()

                if class_name == "person":
                    tracked_ids.add(track_id)

        # Draw detections and tracking IDs
        annotated_frame = result.plot()

        cv2.putText(
            annotated_frame,
            f"Unique tracked workers: {len(tracked_ids)}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

        writer.write(annotated_frame)

        frame_count += 1

        if frame_count % 100 == 0:
            print(f"Processed {frame_count} frames")

    cap.release()
    writer.release()

    print("\nTRACKING COMPLETED")
    print("Frames processed:", frame_count)
    print("Unique tracked worker IDs:", len(tracked_ids))
    print("Output:", OUTPUT_VIDEO)


if __name__ == "__main__":
    track_workers()
