import os
from ultralytics import YOLO

def get_yolo_weights():
    # 1. Check default location
    default_path = "models/yolo_best.pt"
    if os.path.exists(default_path):
        print("✔ Using YOLO weights at:", default_path)
        return default_path

    # 2. Search entire project for .pt files
    for root, dirs, files in os.walk(".", topdown=True):
        for f in files:
            if f.endswith(".pt"):
                fp = os.path.join(root, f)
                print("✔ Found YOLO weights at:", fp)
                return fp

    print("⚠ No YOLO weight (.pt) file found!")
    return None


def load_yolo():
    weights = get_yolo_weights()
    if weights is None:
        return None
    return YOLO(weights)


def yolo_detect(model, image):
    if model is None:
        return None
    results = model(image)
    return results[0].plot()
