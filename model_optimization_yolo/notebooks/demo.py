from ultralytics import YOLO
import torch
import time
import os

# ----------------------------
# 1. Load Pretrained YOLOv8n
# ----------------------------
model_path = "models/yolo_pretrained/yolov8n.pt"
model = YOLO(model_path)

print("Model loaded:", model_path)

# ----------------------------
# 2. Run Inference (demo image)
# ----------------------------
img = "https://ultralytics.com/images/bus.jpg"

start = time.time()
results = model(img)  # inference
end = time.time()


print(f"⏱ Inference time: {end - start:.3f} sec")

# Show results inline (works in notebook)
results[0].show()

# ----------------------------
# 3. Export Model (Optimization)
# ----------------------------
# Export to ONNX and TorchScript
onnx_path = model.export(format="onnx")       # ONNX format
ts_path = model.export(format="torchscript")  # TorchScript format

print("Exported ONNX:", onnx_path)
print("Exported TorchScript:", ts_path)

# ----------------------------
# 4. Compare Sizes
# ----------------------------
sizes = {
    "Original YOLOv8n (.pt)": os.path.getsize(model_path) / 1e6,
    "ONNX": os.path.getsize(onnx_path) / 1e6,
    "TorchScript": os.path.getsize(ts_path) / 1e6,
}

print("\nModel Sizes (MB):")
for k, v in sizes.items():
    print(f"{k:25} : {v:.2f} MB")

# ----------------------------
# 5. Run Inference with ONNX
# ----------------------------
import onnxruntime as ort
import numpy as np
from PIL import Image

# Load image
img = Image.open("bus.jpg").convert("RGB")  # Use local file that was downloaded earlier
img = img.resize((640, 640))
img_np = np.array(img).transpose(2,0,1)[None] / 255.0
img_np = img_np.astype(np.float32)

# Run inference with ONNX Runtime
ort_session = ort.InferenceSession(onnx_path)
start = time.time()
outputs = ort_session.run(None, {"images": img_np})
end = time.time()

print(f"ONNX Inference time: {end - start:.3f} sec")
print("ONNX inference done!")

