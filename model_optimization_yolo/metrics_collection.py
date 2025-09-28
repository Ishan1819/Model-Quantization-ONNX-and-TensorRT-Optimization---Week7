import time
import torch
from ultralytics import YOLO
import cv2
import os
import json
from datetime import datetime

# Create directories
val_dir = "scripts/data/val"
results_dir = "results/metrics"
os.makedirs(val_dir, exist_ok=True)
os.makedirs(results_dir, exist_ok=True)

# Copy test image if needed
source_img = "../notebooks/bus.jpg"
if os.path.exists(source_img):
    import shutil
    shutil.copy2(source_img, os.path.join(val_dir, "bus.jpg"))

# Load model
model = YOLO("models/yolo_pretrained/yolov8n.pt")

# Get validation images
img_files = [os.path.join(val_dir, f) for f in os.listdir(val_dir) if f.endswith(".jpg")]
print(f"Processing {len(img_files)} images from {val_dir}")

# Benchmark settings
num_iterations = 5
batch_sizes = [1, 2, 4]  # Test different batch sizes
metrics = {
    "timestamp": datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
    "device": "cpu",  # Change to "cuda" if using GPU
    "model": "YOLOv8n",
    "num_images": len(img_files),
    "num_iterations": num_iterations,
    "results": []
}

# Run benchmarks
for batch_size in batch_sizes:
    print(f"\nTesting batch size: {batch_size}")
    total_time = 0
    
    for iteration in range(num_iterations):
        start = time.perf_counter()
        for img_path in img_files:
            img = cv2.imread(img_path)
            if img is not None:
                results = model.predict(img, device=metrics["device"])
            else:
                print(f"Failed to load image: {img_path}")
        end = time.perf_counter()
        total_time += (end - start)
        
    avg_time = total_time / num_iterations
    fps = len(img_files) / avg_time
    
    batch_metrics = {
        "batch_size": batch_size,
        "avg_fps": float(f"{fps:.2f}"),
        "avg_time_per_iteration": float(f"{avg_time:.2f}"),
        "total_time": float(f"{total_time:.2f}")
    }
    metrics["results"].append(batch_metrics)
    
    print(f"Batch size {batch_size}:")
    print(f"Average FPS: {fps:.2f}")
    print(f"Average time per iteration: {avg_time:.2f} seconds")

# Save metrics
metrics_file = os.path.join(results_dir, f"benchmark_results_{metrics['timestamp']}.json")
with open(metrics_file, "w") as f:
    json.dump(metrics, f, indent=4)

print(f"\nMetrics saved to: {metrics_file}")