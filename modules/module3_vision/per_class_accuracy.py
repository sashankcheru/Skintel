"""
Module 3 — per_class_accuracy.py
Per-disease accuracy on the REAL held-out test set. Same approach as
bias_audit.py, grouped by disease instead of skin tone.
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
            "disease": row["label_collapsed"],
            "correct": pred_idx == true_idx,
        })

res_df = pd.DataFrame(results)
summary = res_df.groupby("disease")["correct"].agg(["mean", "count"])
summary.columns = ["accuracy", "n_test_samples"]
summary = summary.sort_values("accuracy", ascending=False)

print(f"Total evaluated: {len(res_df)}")
print(f"Total diseases with test coverage: {len(summary)}")
print()
print("=== Top 15 best-performing diseases ===")
print(summary.head(15))
print()
print("=== Bottom 15 worst-performing diseases ===")
print(summary.tail(15))
print()
summary.to_csv("data/processed/module3_per_class_accuracy.csv")
print("Full table saved to data/processed/module3_per_class_accuracy.csv")