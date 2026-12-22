import torch
from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
from torchvision.utils import draw_segmentation_masks, draw_bounding_boxes
from torchvision.transforms.functional import to_tensor, to_pil_image
from PIL import Image

# 1. Load Pretrained Mask R-CNN (COCO 91 classes: car, person, traffic light, etc.)
weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT
model = maskrcnn_resnet50_fpn(weights=weights).eval()
categories = weights.meta["categories"]

# 2. Load Image (Replace with any local street photo path)
img_pil = Image.open("street_sample.png").convert("RGB")
img_tensor = to_tensor(img_pil)

# 3. Run Instance Segmentation
with torch.no_grad():
    pred = model([img_tensor])[0]

# 4. Filter High-Confidence Detections (> 0.80)
keep = pred["scores"] > 0.80
boxes = pred["boxes"][keep]
labels = [f"{categories[i]}: {s:.2f}" for i, s in zip(pred["labels"][keep], pred["scores"][keep])]
masks = pred["masks"][keep].squeeze(1) > 0.5  # Convert soft masks to boolean

print(f"Total Instances Detected: {len(labels)}")
for lbl in labels:
    print(" -", lbl)

# 5. Overlay Instance Masks & Bounding Boxes
img_uint8 = (img_tensor * 255).to(torch.uint8)
res = draw_segmentation_masks(img_uint8, masks=masks, alpha=0.5)
res = draw_bounding_boxes(res, boxes=boxes, labels=labels, colors="yellow", width=2)
to_pil_image(res).save("output/maskrcnn_street_result.png")
