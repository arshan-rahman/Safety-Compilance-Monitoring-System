
import cv2
from pathlib import Path
from collections import defaultdict, Counter
import csv
from ultralytics import YOLO


# =====================================================
# 1. PROJECT PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "best.pt"

INPUT_VIDEO = BASE_DIR / "videos" / "input" / "construction_site.mp4"

OUTPUT_DIR = BASE_DIR / "videos" / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_VIDEO = OUTPUT_DIR / "ppe_association.mp4"
REPORT_FILE = OUTPUT_DIR / "safety_report.csv"


# =====================================================
# 2. DETECTION SETTINGS
# =====================================================

CONFIDENCE = 0.25
IMAGE_SIZE = 640

TRACKER = "bytetrack.yaml"

# PPE association regions inside a worker's bounding box.
# Values are proportions of the worker bounding box.
HELMET_REGION = (0.00, 0.00, 1.00, 0.45)
VEST_REGION = (0.10, 0.25, 0.90, 0.85)


# =====================================================
# 3. LOAD YOLO MODEL
# =====================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}\n"
        "Place your trained best.pt inside the models folder."
    )

if not INPUT_VIDEO.exists():
    raise FileNotFoundError(
        f"Input video not found: {INPUT_VIDEO}\n"
        "Place construction_site.mp4 inside videos/input."
    )

print("Loading PPE detection model...")

model = YOLO(str(MODEL_PATH))

# Convert model class names into lowercase names.
if isinstance(model.names, dict):
    CLASS_NAMES = {
        int(class_id): str(name).lower().strip()
        for class_id, name in model.names.items()
    }
else:
    CLASS_NAMES = {
        class_id: str(name).lower().strip()
        for class_id, name in enumerate(model.names)
    }

print("\nModel classes:")
for class_id, name in CLASS_NAMES.items():
    print(f"{class_id}: {name}")


# =====================================================
# 4. FIND REQUIRED CLASS IDs
# =====================================================

def find_class_id(possible_names):
    """
    Find a class ID using possible class names.
    """

    for class_id, class_name in CLASS_NAMES.items():
        if class_name in possible_names:
            return class_id

    return None


PERSON_ID = find_class_id({"person"})
HELMET_ID = find_class_id({"helmet"})
VEST_ID = find_class_id({"vest"})
NO_HELMET_ID = find_class_id({"no_helmet"})
NO_VEST_ID = find_class_id({"no_vest"})


if PERSON_ID is None:
    raise ValueError("Person class not found in your trained model.")

if HELMET_ID is None:
    raise ValueError("Helmet class not found in your trained model.")

if VEST_ID is None:
    raise ValueError("Vest class not found in your trained model.")

if NO_HELMET_ID is None:
    print("WARNING: no_helmet class not found.")

if NO_VEST_ID is None:
    print("WARNING: no_vest class not found.")


# =====================================================
# 5. HELPER FUNCTIONS
# =====================================================

def get_box_coordinates(box):
    """
    Convert YOLO bounding box into integer coordinates.
    """

    return tuple(map(int, box.xyxy[0].tolist()))


def get_center(box):
    """
    Calculate center point of a bounding box.
    """

    x1, y1, x2, y2 = box

    center_x = (x1 + x2) // 2
    center_y = (y1 + y2) // 2

    return center_x, center_y


def inside_region(point, worker_box, region):
    """
    Check whether a PPE detection center lies
    inside a selected region of a worker bounding box.
    """

    px, py = point

    wx1, wy1, wx2, wy2 = worker_box

    worker_width = wx2 - wx1
    worker_height = wy2 - wy1

    rx1, ry1, rx2, ry2 = region

    region_x1 = wx1 + int(worker_width * rx1)
    region_y1 = wy1 + int(worker_height * ry1)

    region_x2 = wx1 + int(worker_width * rx2)
    region_y2 = wy1 + int(worker_height * ry2)

    return (
        region_x1 <= px <= region_x2
        and region_y1 <= py <= region_y2
    )


def get_ppe_status(
    worker_box,
    detections,
    positive_class_id,
    negative_class_id,
    region
):
    """
    Determine whether a particular PPE item is:
    PRESENT, MISSING, or UNKNOWN.
    """

    positive_found = False
    negative_found = False

    for detection in detections:

        class_id = detection["class_id"]
        center = detection["center"]

        if not inside_region(center, worker_box, region):
            continue

        if class_id == positive_class_id:
            positive_found = True

        elif (
            negative_class_id is not None
            and class_id == negative_class_id
        ):
            negative_found = True

    # Conflicting evidence.
    if positive_found and negative_found:
        return "UNKNOWN"

    if negative_found:
        return "MISSING"

    if positive_found:
        return "PRESENT"

    return "UNKNOWN"


def get_worker_status(helmet_status, vest_status):
    """
    Calculate the overall worker safety status.
    """

    if (
        helmet_status == "MISSING"
        or vest_status == "MISSING"
    ):
        return "VIOLATION"

    if (
        helmet_status == "PRESENT"
        and vest_status == "PRESENT"
    ):
        return "SAFE"

    return "UNKNOWN"


# =====================================================
# 6. VIDEO INITIALIZATION
# =====================================================

cap = cv2.VideoCapture(str(INPUT_VIDEO))

if not cap.isOpened():
    raise RuntimeError("Could not open input video.")

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 25.0

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    str(OUTPUT_VIDEO),
    fourcc,
    fps,
    (frame_width, frame_height)
)

if not out.isOpened():
    cap.release()
    raise RuntimeError("Could not create output video.")


# =====================================================
# 7. TRACKING AND PPE ASSOCIATION
# =====================================================

print("\nStarting PPE-worker association...")

frame_count = 0

# Store observed tracking IDs.
tracked_worker_ids = set()

# Count worker statuses across frames.
worker_status_counts = defaultdict(
    lambda: {
        "SAFE": 0,
        "VIOLATION": 0,
        "UNKNOWN": 0
    }
)
worker_ppe_counts = defaultdict(lambda: {"helmet": Counter(), "vest": Counter()})


while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_count += 1

    # -------------------------------------------------
    # YOLO DETECTION + TRACKING
    # -------------------------------------------------

    results = model.track(
        source=frame,
        persist=True,
        tracker=TRACKER,
        conf=CONFIDENCE,
        imgsz=IMAGE_SIZE,
        verbose=False
    )

    result = results[0]

    detections = []
    workers = []

    boxes = result.boxes

    # -------------------------------------------------
    # EXTRACT DETECTIONS
    # -------------------------------------------------

    if boxes is not None and len(boxes) > 0:

        for index, box in enumerate(boxes):

            class_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())

            coordinates = get_box_coordinates(box)
            center = get_center(coordinates)

            detection_data = {
                "class_id": class_id,
                "confidence": confidence,
                "box": coordinates,
                "center": center
            }

            detections.append(detection_data)

            # Identify workers.
            if class_id == PERSON_ID:

                track_id = None

                if boxes.id is not None:
                    track_id = int(boxes.id[index].item())

                # Ignore worker detections without tracking IDs.
                if track_id is not None:

                    workers.append({
                        "track_id": track_id,
                        "box": coordinates
                    })

                    tracked_worker_ids.add(track_id)

    # -------------------------------------------------
    # ASSOCIATE PPE WITH EACH WORKER
    # -------------------------------------------------

    for worker in workers:

        track_id = worker["track_id"]
        worker_box = worker["box"]

        helmet_status = get_ppe_status(
            worker_box=worker_box,
            detections=detections,
            positive_class_id=HELMET_ID,
            negative_class_id=NO_HELMET_ID,
            region=HELMET_REGION
        )

        vest_status = get_ppe_status(
            worker_box=worker_box,
            detections=detections,
            positive_class_id=VEST_ID,
            negative_class_id=NO_VEST_ID,
            region=VEST_REGION
        )

        overall_status = get_worker_status(
            helmet_status,
            vest_status
        )

        worker_status_counts[track_id][overall_status] += 1
        worker_ppe_counts[track_id]["helmet"][helmet_status] += 1
        worker_ppe_counts[track_id]["vest"][vest_status] += 1

        # -------------------------------------------------
        # DRAW WORKER BOUNDING BOX
        # -------------------------------------------------

        x1, y1, x2, y2 = worker_box

        if overall_status == "SAFE":
            color = (0, 200, 0)

        elif overall_status == "VIOLATION":
            color = (0, 0, 255)

        else:
            color = (0, 165, 255)

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            4
        )

        # -------------------------------------------------
        # DRAW WORKER STATUS LABEL
        # -------------------------------------------------

        label = (
            f"ID {track_id} | {overall_status}"
        )

        ppe_label = (
            f"Helmet: {helmet_status} | Vest: {vest_status}"
        )

        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 25, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.20,
            color,
            2
        )

        cv2.putText(
            frame,
            ppe_label,
            (x1, min(y2 + 20, frame_height - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.00,
            color,
            2
        )

    # -------------------------------------------------
    # FRAME INFORMATION
    # -------------------------------------------------

    cv2.putText(
        frame,
        f"Frame: {frame_count}",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Tracked IDs: {len(tracked_worker_ids)}",
        (20, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # Save processed frame.
    out.write(frame)

    if frame_count % 100 == 0:
        print(f"Processed {frame_count} frames")


# =====================================================
# 8. RELEASE RESOURCES
# =====================================================

cap.release()
out.release()

cv2.destroyAllWindows()


# =====================================================
# 9. FINAL SUMMARY
# =====================================================

print("\n" + "=" * 50)
print("PPE ASSOCIATION COMPLETED")
print("=" * 50)

print(f"Frames processed: {frame_count}")

print(
    f"Unique tracked IDs observed: {len(tracked_worker_ids)}"
)

print(f"Output video: {OUTPUT_VIDEO}")


def most_observed_status(counts):
    """Return the most frequently observed status, resolving ties as UNKNOWN."""
    if not counts:
        return "UNKNOWN"
    highest = max(counts.values())
    winners = [status for status, count in counts.items() if count == highest]
    return winners[0] if len(winners) == 1 else "UNKNOWN"


with REPORT_FILE.open("w", newline="", encoding="utf-8") as report_file:
    fieldnames = ["worker_id", "helmet_status", "vest_status", "overall_status"]
    writer = csv.DictWriter(report_file, fieldnames=fieldnames)
    writer.writeheader()
    for track_id in sorted(tracked_worker_ids):
        writer.writerow({
            "worker_id": track_id,
            "helmet_status": most_observed_status(worker_ppe_counts[track_id]["helmet"]),
            "vest_status": most_observed_status(worker_ppe_counts[track_id]["vest"]),
            "overall_status": most_observed_status(worker_status_counts[track_id]),
        })

print(f"Safety report: {REPORT_FILE}")

print("\nWorker-wise status observations:")

for track_id in sorted(worker_status_counts):

    counts = worker_status_counts[track_id]

    print(f"\nWorker ID: {track_id}")
    print(f"SAFE observations: {counts['SAFE']}")
    print(f"VIOLATION observations: {counts['VIOLATION']}")
    print(f"UNKNOWN observations: {counts['UNKNOWN']}")

print("\nNote: Status counts represent frame observations,")
print("not necessarily unique workers or independent violations.")

print("\nAll processing completed successfully!")



