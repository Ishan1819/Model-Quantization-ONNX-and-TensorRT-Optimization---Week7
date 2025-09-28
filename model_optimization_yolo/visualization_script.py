import cv2
import os
from ultralytics import YOLO

# Create directories
vis_dir = "results/visualizations"
os.makedirs(vis_dir, exist_ok=True)

# Load model
model = YOLO("models/yolo_pretrained/yolov8n.pt")

# Process and save visualizations
img_path = "scripts/data/val/bus.jpg"
results = model(img_path)

for i, result in enumerate(results):
    # Save detection visualization
    result.save(os.path.join(vis_dir, f"detection_{i}.jpg"))

print(f"Visualizations saved to: {vis_dir}")