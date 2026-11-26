from ultralytics import YOLO

# Load pretrained YOLOv8 Nano
model = YOLO("yolov8n.pt")

# Run detection on a sample image
results = model.predict(
    source="https://ultralytics.com/images/bus.jpg",
    conf=0.5,
    save=True
)

print("Detection completed!")