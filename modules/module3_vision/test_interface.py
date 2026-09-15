"""
Module 3 — test_interface.py
Quick visual sanity-check tool for the trained checkpoint. NOT Module 6 —
this is a debugging/demo tool only, with none of Module 5's symptom
confirmation, blood gate, or calibration layered on top. Raw classifier
output only — do not present this as a finished diagnostic interface.
"""

import json
import torch
import gradio as gr
from PIL import Image
import torchvision.transforms as T

from modules.module3_vision.model import SwinTClassifier

CHECKPOINT_PATH = "models/checkpoints/swin_t_module3_best.pth"
LABEL_MAP_JSON = "data/processed/module3_label_to_idx.json"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

with open(LABEL_MAP_JSON) as f:
    label_to_idx = json.load(f)
idx_to_label = {v: k for k, v in label_to_idx.items()}
num_classes = len(label_to_idx)

model = SwinTClassifier(num_classes=num_classes, pretrained=False)
state_dict = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
model.load_state_dict(state_dict)
model.to(device)
model.eval()

transform = T.Compose([
    T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC),
    T.ToTensor(),
    T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def predict(image: Image.Image):
    if image is None:
        return {}
    image = image.convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]

    top5_probs, top5_idx = torch.topk(probs, k=5)
    results = {
        idx_to_label[idx.item()]: float(prob.item())
        for idx, prob in zip(top5_idx, top5_probs)
    }
    return results


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload a skin lesion image"),
    outputs=gr.Label(num_top_classes=5, label="Top 5 predicted diseases"),
    title="SkinTel — Module 3 Baseline Classifier (debug tool, not Module 6)",
    description=(
        "Raw Swin-T classifier output only. No symptom confirmation, "
        "no blood gate, no uncertainty calibration — those are Module 5. "
        "Trained on a real-availability-filtered subset (14,448 images) "
        "of 4 public datasets. Baseline result, not clinical-grade."
    ),
)

if __name__ == "__main__":
    demo.launch()