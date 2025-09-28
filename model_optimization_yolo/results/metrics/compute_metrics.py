from ultralytics import YOLO

def evaluate_model(model_path="models/yolo_pretrained/yolov8n.pt", data="coco128.yaml"):
    """Evaluate YOLO model on validation set and return metrics"""
    model = YOLO(model_path)
    metrics = model.val(data=data)
    print("Metrics:", metrics)
    return metrics

if __name__ == "__main__":
    evaluate_model()
