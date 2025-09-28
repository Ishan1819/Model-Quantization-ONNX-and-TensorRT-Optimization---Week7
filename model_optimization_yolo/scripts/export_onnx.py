# export_onnx.py
from ultralytics import YOLO  # Ultralytics YOLO library
import os

# Set paths
weights_path = "models/yolo_pretrained/yolov8n.pt"  # pretrained YOLO
onnx_dir = "models/onnx/"
os.makedirs(onnx_dir, exist_ok=True)

# Load model
model = YOLO(weights_path)

# Export to ONNX FP32
model.export(format="onnx", opset=17, dynamic=True)  # default saves to same folder as .pt

print("YOLO model exported to ONNX!")
