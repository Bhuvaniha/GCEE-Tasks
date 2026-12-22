#import urllib.request
import torch
#import torchvision.transforms
from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# 1. Load Pretrained DeepLabV3-ResNet50
weights = DeepLabV3_ResNet50_Weights.DEFAULT
model = deeplabv3_resnet50(weights=weights).eval()
categories = weights.meta["categories"]

# 2. Download Sample Street/Traffic Image
img = Image.open("street_sample.png").convert("RGB")

# 3. Preprocess & Run Inference
preprocess = weights.transforms()
input_tensor = preprocess(img).unsqueeze(0)

with torch.no_grad():
    output = model(input_tensor)["out"][0]  # Shape: (21, H, W)
pred_mask = output.argmax(0).byte().cpu().numpy()

# 4. Print Detected Semantic Classes
unique_classes = np.unique(pred_mask)
detected_names = [categories[c] for c in unique_classes if c != 0]
print("Detected Semantic Classes:", detected_names)
print("Output Mask Shape:", pred_mask.shape)

# 5. Colorize & Save Result
palette = np.random.randint(0, 255, size=(21, 3), dtype=np.uint8)
palette[0] = [0, 0, 0]  # Keep background black
color_mask = palette[pred_mask]

fig, ax = plt.subplots(1, 2, figsize=(10, 5))
ax[0].imshow(img); ax[0].set_title("Input Scene")
ax[1].imshow(Image.fromarray(color_mask).resize(img.size)); ax[1].set_title("DeepLabV3 Semantic Mask")
for a in ax: a.axis("off")
plt.tight_layout()
plt.savefig("output/deeplabv3_street_result.png")
