# demo.ipynb
from ultralytics import YOLO
from utils.optimization_utils import quantize_dynamic, export_to_onnx, export_to_tensorrt
from utils.visualization_utils import plot_predictions

# Load pretrained YOLO
model = YOLO("models/yolo_pretrained/yolov8n.pt")

# Run inference on sample image
results = model("data/sample.jpg")
plot_predictions(results, "data/sample.jpg", save_path="results/visualization/sample_pred.png")

# ---- Optimization Workflows ----
# 1. Quantization
quant_model = quantize_dynamic(model)
quant_model.save("models/yolo_pretrained/yolov8n_quantized.pt")

# 2. ONNX Export
onnx_path = export_to_onnx(model)

# 3. TensorRT Export (needs TensorRT installed)
trt_path = export_to_tensorrt(model)

print("✅ All optimization workflows completed.")
