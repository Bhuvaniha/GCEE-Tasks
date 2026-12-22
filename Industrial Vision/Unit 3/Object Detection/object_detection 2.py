# -*- coding: utf-8 -*-
"""
Combined YOLOv5 + YOLOv8 object detection.

Usage:
    python object_detection.py [image]
    python object_detection.py bus.jpg
If no image is given, the default Ultralytics bus demo image is used.
"""

import sys
import os

DEFAULT_IMAGE = "bus.jpg"
IMAGE = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_IMAGE

HERE = os.path.dirname(os.path.abspath(__file__))
YOLOV5_WEIGHTS = os.path.join(HERE, "yolov5s.pt")
YOLOV8_WEIGHTS = os.path.join(HERE, "yolov8n.pt")


def run_yolov5(image):
    import torch

    print("\n=== YOLOv5 ===")
    if os.path.exists(YOLOV5_WEIGHTS):
        model = torch.hub.load("ultralytics/yolov5", "custom", path=YOLOV5_WEIGHTS)
    else:
        model = torch.hub.load("ultralytics/yolov5", "yolov5s", pretrained=True)

    model.conf = 0.25
    model.iou = 0.45

    results = model(image)
    results.print()
    table = results.pandas().xyxy[0]
    print(table)
    results.save()
    print(f"YOLOv5 found {len(table)} objects (saved under runs/).")


def run_yolov8(image):
    from ultralytics import YOLO

    print("\n=== YOLOv8 ===")
    model = YOLO(YOLOV8_WEIGHTS)
    result = model.predict(image, conf=0.25)[0]

    for box in result.boxes:
        name = result.names[int(box.cls)]
        xyxy = [round(v) for v in box.xyxy[0].tolist()]
        print(f"{name:15s} {float(box.conf):.2f} {xyxy}")

    result.save(filename="yolov8_output.jpg")
    print(f"YOLOv8 found {len(result.boxes)} objects (saved to yolov8_output.jpg).")


if __name__ == "__main__":
    if not os.path.exists(IMAGE) and not IMAGE.startswith("http"):
        sys.exit(f"Image not found: {IMAGE}")

    run_yolov5(IMAGE)
    run_yolov8(IMAGE)
