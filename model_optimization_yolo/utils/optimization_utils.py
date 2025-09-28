import torch
from ultralytics import YOLO

# ------------------------
# 1. PyTorch Quantization
# ------------------------
def quantize_dynamic(model):
    """Apply dynamic quantization (INT8 for Linear layers)."""
    model.fuse()
    model.model = torch.quantization.quantize_dynamic(
        model.model, {torch.nn.Linear}, dtype=torch.qint8
    )
    print("Model quantized (Dynamic INT8).")
    return model

# ------------------------
# 2. ONNX Export
# ------------------------
def export_to_onnx(model, save_path="models/yolo_pretrained/yolov8n.onnx"):
    """Export YOLO model to ONNX format."""
    success = model.export(format="onnx", opset=12, simplify=True)
    print(f"Exported to ONNX: {save_path}" if success else "ONNX export failed.")
    return save_path

# ------------------------
# 3. TensorRT Export
# ------------------------
def export_to_tensorrt(model, save_path="models/yolo_pretrained/yolov8n.engine"):
    """Export YOLO model to TensorRT engine."""
    success = model.export(format="engine", half=True, dynamic=True)
    print(f"Exported to TensorRT: {save_path}" if success else "TensorRT export failed.")
    return save_path
