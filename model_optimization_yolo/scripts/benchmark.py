import time
import torch
from ultralytics import YOLO
import cv2
import os
import shutil
import json
import numpy as np
from datetime import datetime

# Create directories
val_dir = "data/val"
results_dir = "results"
metrics_dir = os.path.join(results_dir, "metrics")
vis_dir = os.path.join(results_dir, "visualizations")

for d in [val_dir, metrics_dir, vis_dir]:
    os.makedirs(d, exist_ok=True)

# Copy bus.jpg from notebooks to data/val if it exists
source_img = "../notebooks/bus.jpg"
if os.path.exists(source_img):
    shutil.copy2(source_img, os.path.join(val_dir, "bus.jpg"))
else:
    raise FileNotFoundError(f"Source image not found: {source_img}")

# Load PyTorch YOLO model
model = YOLO("models/yolo_pretrained/yolov8n.pt")

# Get list of validation images
img_files = [os.path.join(val_dir, f) for f in os.listdir(val_dir) if f.endswith(".jpg")]
print(f"Processing {len(img_files)} images from {val_dir}")

# Benchmark settings
num_iterations = 5
metrics = {
    "timestamp": datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
    "model_type": "YOLOv8n",
    "device": "cpu",  # Change to "cuda" if using GPU
    "num_images": len(img_files),
    "num_iterations": num_iterations,
    "results": []
}

# Run benchmark
total_time = 0
per_image_times = []

for iteration in range(num_iterations):
    print(f"\nIteration {iteration + 1}/{num_iterations}")
    start = time.perf_counter()
    
    for img_path in img_files:
        img = cv2.imread(img_path)
        if img is not None:
            img_start = time.perf_counter()
            results = model.predict(img, device=metrics["device"])
            img_end = time.perf_counter()
            
            # Save visualization for first iteration
            if iteration == 0:
                for i, r in enumerate(results):
                    r.save(os.path.join(vis_dir, f"detection_{i}.jpg"))
            
            per_image_times.append(img_end - img_start)
        else:
            print(f"Failed to load image: {img_path}")
    
    end = time.perf_counter()
    iter_time = end - start
    total_time += iter_time
    
    print(f"Iteration time: {iter_time:.2f} seconds")

# Calculate metrics
avg_time = total_time / num_iterations
fps = len(img_files) / avg_time

metrics["results"] = {
    "average_fps": float(f"{fps:.2f}"),
    "average_time_per_iteration": float(f"{avg_time:.2f}"),
    "total_time": float(f"{total_time:.2f}"),
    "average_time_per_image": float(f"{np.mean(per_image_times):.4f}"),
    "std_dev_time_per_image": float(f"{np.std(per_image_times):.4f}")
}

# Save metrics
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
metrics_file = os.path.join(metrics_dir, f"benchmark_results_{timestamp}.json")
with open(metrics_file, "w") as f:
    json.dump(metrics, f, indent=4)

# Print results
print("\n=== Benchmark Results ===")
print(f"Average FPS: {fps:.2f}")
print(f"Average time per iteration: {avg_time:.2f} seconds")
print(f"Average time per image: {np.mean(per_image_times):.4f} seconds")
print(f"\nResults saved to: {metrics_file}")
print(f"Visualizations saved to: {vis_dir}")