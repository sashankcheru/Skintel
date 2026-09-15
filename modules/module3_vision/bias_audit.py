"""
Module 3 — bias_audit.py
Breaks down REAL held-out test accuracy by Fitzpatrick skin type bin.
Directly addresses the project's documented goal: monitor bias across
skin tones from day one. Answers "does the model perform worse on
darker skin?" with actual measured numbers, not anecdote.
"""

import os
import torch
import pandas as pd
from PIL import Image

from modules.module3_vision.dataset import build_split_index, load_label_to_idx, _build_transform, RAW_ROOT
from modules.module3_vision.model import SwinTClassifier

CHECKPOINT_PATH = "models/checkpoints/swin_t_module3_best.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

df = build_split_index()
test_df = df[df["final_split"] == "test"].reset_index(drop=True)

label_to_idx = load_label_to_idx()
num_classes = len(label_to_idx)

model = SwinTClassifier(num_classes=num_classes, pretrained=False)
state_dict = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
model.load_state_dict(state_dict)
model.to(device)
model.eval()

transform = _build_transform("test")


def fitz_bin(f):
    if f in (1, 2):
        return "I-II (lightest)"
    elif f in (3, 4):
        return "III-IV (medium)"
    elif f in (5, 6):
        return "V-VI (darkest)"
    else:
        return "Unknown (-1)"


results = []
with torch.no_grad():
    for _, row in test_df.iterrows():
        img_path = os.path.join(RAW_ROOT, row["image_path"])
        if not os.path.exists(img_path):
            continue
        try:
            image = Image.open(img_path).convert("RGB")
        except OSError:
            continue
        tensor = transform(image).unsqueeze(0).to(device)
        logits = model(tensor)
        pred_idx = logits.argmax(dim=1).item()
        true_idx = label_to_idx[row["label_collapsed"]]

        results.append({
            "fitz_bin": fitz_bin(row["fitzpatrick_type"]),
            "correct": pred_idx == true_idx,
        })

res_df = pd.DataFrame(results)

print(f"Total evaluated: {len(res_df)}")
print()
print("=== Accuracy by Fitzpatrick skin type bin ===")
summary = res_df.groupby("fitz_bin")["correct"].agg(["mean", "count"])
summary.columns = ["accuracy", "n_samples"]
print(summary.sort_index())