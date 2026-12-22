import argparse
import os
import sys

try:
    import pyttsx3
except ImportError:
    pyttsx3 = None

HERE = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(HERE, "input")
OUTPUT_DIR = os.path.join(HERE, "output")
YOLOV5_WEIGHTS = os.path.join(HERE, "yolov5s.pt")
YOLOV8_WEIGHTS = os.path.join(HERE, "yolov8n.pt")

_engine = None
_speak_enabled = True


def say(text):
    global _engine
    if not _speak_enabled:
        return
    print("\n[VOICE] " + text)
    if pyttsx3 is None:
        return
    try:
        if _engine is None:
            _engine = pyttsx3.init()
            _engine.setProperty("rate", 160)
        _engine.say(text)
        _engine.runAndWait()
    except Exception as error:
        print("(voice not available:", error, ")")


def find_asset(name):
    for folder in (os.getcwd(), HERE, INPUT_DIR, os.path.dirname(HERE)):
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            return path
    return name


def out_path(name):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    return os.path.join(OUTPUT_DIR, name)


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def nms(boxes, scores, threshold=0.5):
    order = sorted(range(len(boxes)), key=lambda i: scores[i], reverse=True)
    keep = []
    while order:
        best = order.pop(0)
        keep.append(best)
        order = [i for i in order if iou(boxes[best], boxes[i]) <= threshold]
    return keep


def step_iou_nms(image=None):
    say("Lesson one. A detector predicts a box, a class label and a confidence score. "
        "Intersection over union measures how much two boxes overlap.")
    boxes = [[50, 50, 200, 200], [60, 60, 210, 210], [300, 300, 400, 400]]
    scores = [0.90, 0.75, 0.80]
    print("IoU of box 0 and box 1:", round(iou(boxes[0], boxes[1]), 3))
    print("Boxes kept after NMS:", nms(boxes, scores))
    say("Non maximum suppression keeps the highest scoring box and removes boxes that "
        "overlap it too much. Boxes zero and two remain.")


def step_yolov5(image):
    import torch
    say("YOLO means you only look once. It is a one stage detector that predicts all boxes "
        "and classes in a single pass, so it is fast.")
    if os.path.exists(YOLOV5_WEIGHTS):
        say("Loading the local YOLO version five weights.")
        model = torch.hub.load("ultralytics/yolov5", "custom", path=YOLOV5_WEIGHTS,
                               trust_repo=True)
    else:
        say("Loading the small YOLO version five model, pretrained on the COCO dataset, from Torch Hub.")
        model = torch.hub.load("ultralytics/yolov5", "yolov5s", pretrained=True,
                               trust_repo=True)
    model.conf = 0.25
    model.iou = 0.45
    say("Running detection with a confidence threshold of zero point two five.")
    results = model(image)
    results.print()
    table = results.pandas().xyxy[0]
    print(table)
    results.save()
    say(f"I found {len(table)} objects. The output image is in the runs folder.")


def step_yolov8(image):
    from ultralytics import YOLO
    say("YOLO version eight is anchor free. It predicts object boxes directly, without preset anchor shapes.")
    say("Loading the nano model, the smallest and fastest.")
    model = YOLO(find_asset("yolov8n.pt"))
    say("Predicting, keeping detections with confidence of at least twenty five percent.")
    result = model.predict(image, conf=0.25)[0]
    for box in result.boxes:
        name = result.names[int(box.cls)]
        xyxy = [round(v) for v in box.xyxy[0].tolist()]
        print(f"{name:15s} {float(box.conf):.2f} {xyxy}")
    saved = out_path("yolov8_output.jpg")
    result.save(filename=saved)
    say(f"I found {len(result.boxes)} objects and saved the result image.")


def step_ssd(image):
    import torch
    from torchvision.io import ImageReadMode, read_image
    from torchvision.models.detection import ssd300_vgg16, SSD300_VGG16_Weights
    from torchvision.transforms.functional import to_pil_image
    from torchvision.utils import draw_bounding_boxes

    say("SSD, the single shot detector, is a one stage model. It detects objects from "
        "several feature maps of different sizes, using default boxes.")
    say("Loading the model with weights pretrained on the COCO dataset.")
    weights = SSD300_VGG16_Weights.DEFAULT
    model = ssd300_vgg16(weights=weights)
    model.eval()
    say("Reading the image and applying the preprocessing that matches these weights.")
    img = read_image(image, mode=ImageReadMode.RGB)
    batch = [weights.transforms()(img)]
    with torch.no_grad():
        output = model(batch)[0]
    say("Keeping only detections with a score of at least one half.")
    keep = output["scores"] >= 0.5
    boxes = output["boxes"][keep]
    names = [weights.meta["categories"][i] for i in output["labels"][keep].tolist()]
    labels = [f"{n} {s:.2f}" for n, s in zip(names, output["scores"][keep].tolist())]
    for label, box in zip(labels, boxes.tolist()):
        print(label, [round(v) for v in box])
    if len(boxes):
        img = draw_bounding_boxes(img, boxes, labels=labels, width=3)
    saved = out_path("ssd_output.jpg")
    to_pil_image(img).save(saved)
    say(f"I found {len(boxes)} objects and saved the result image.")


def step_faster_rcnn(image):
    import torch
    from torchvision.io import ImageReadMode, read_image
    from torchvision.models.detection import (
        fasterrcnn_resnet50_fpn_v2,
        FasterRCNN_ResNet50_FPN_V2_Weights,
    )
    from torchvision.transforms.functional import to_pil_image
    from torchvision.utils import draw_bounding_boxes

    say("Faster R C N N is a two stage detector. A region proposal network first suggests "
        "likely object regions, then a second stage classifies and refines each one.")
    say("Loading the model with weights pretrained on the COCO dataset.")
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model = fasterrcnn_resnet50_fpn_v2(weights=weights)
    model.eval()
    say("Reading the image and applying the preprocessing that matches these weights.")
    img = read_image(image, mode=ImageReadMode.RGB)
    batch = [weights.transforms()(img)]
    with torch.no_grad():
        output = model(batch)[0]
    say("Keeping only detections with a score of at least one half.")
    keep = output["scores"] >= 0.5
    boxes = output["boxes"][keep]
    names = [weights.meta["categories"][i] for i in output["labels"][keep].tolist()]
    labels = [f"{n} {s:.2f}" for n, s in zip(names, output["scores"][keep].tolist())]
    for label, box in zip(labels, boxes.tolist()):
        print(label, [round(v) for v in box])
    if len(boxes):
        img = draw_bounding_boxes(img, boxes, labels=labels, width=3)
    saved = out_path("faster_rcnn_output.jpg")
    to_pil_image(img).save(saved)
    say(f"I found {len(boxes)} objects and saved the result image.")


STEPS = {
    1: ("IoU + NMS", step_iou_nms),
    2: ("YOLOv5", step_yolov5),
    3: ("YOLOv8", step_yolov8),
    4: ("SSD", step_ssd),
    5: ("Faster R-CNN", step_faster_rcnn),
    6: ("YOLOv5 + YOLOv8 Combined", None),
}


def main():
    parser = argparse.ArgumentParser(description="Object detection demos in one file, with voice.")
    parser.add_argument("--image", default="bus.jpg",
                        help="Image path or URL (SSD/Faster R-CNN need a local file).")
    parser.add_argument("--step", type=int, choices=sorted(STEPS),
                        help="Run only one step (1-6). Default: run all.")
    parser.add_argument("--no-voice", action="store_true",
                        help="Print narration without speaking.")
    args = parser.parse_args()

    if args.no_voice:
        global pyttsx3
        pyttsx3 = None

    image = args.image
    if not image.startswith(("http://", "https://")):
        image = find_asset(image)
        if not os.path.isfile(image):
            parser.error(f"image not found: {args.image}")

    steps = [args.step] if args.step else sorted(STEPS)
    global _speak_enabled
    for num in steps:
        name, fn = STEPS[num]
        print(f"STEP {num}: {name}")
        _speak_enabled = num == 1
        if num == 6:
            step_yolov5(image)
            step_yolov8(image)
        else:
            fn(image)


if __name__ == "__main__":
    sys.exit(main())
