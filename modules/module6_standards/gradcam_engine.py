"""
Module 6 — gradcam_engine.py
Grad-CAM explainability overlay for Swin-T predictions, plus Monte Carlo
Dropout uncertainty estimation.

NOTE: Grad-CAM was originally designed for CNNs (conv feature maps).
Swin-T is a transformer — grad-cam library support for Swin architectures
is narrower than for CNNs. This uses the pytorch-grad-cam library's
generic activation-based approach targeting the last stage's output
before pooling. Validate visually against a few known cases before
trusting this for real clinician-facing explanations.
"""

import numpy as np
import torch
import cv2
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

from modules.module3_vision.model import SwinTClassifier

MC_DROPOUT_PASSES = 50


def generate_gradcam(
    model: SwinTClassifier,
    image_tensor: torch.Tensor,   # [1, 3, 224, 224], already normalized
    original_image_rgb: np.ndarray,  # [H, W, 3], 0-255, for overlay
    target_class: int,
    device: torch.device,
) -> np.ndarray:
    """
    Returns an RGB heatmap-overlaid image (0-255 uint8) highlighting the
    regions that drove the model's prediction for target_class.
    """
    target_layer = model.backbone.layers[-1].blocks[-1].norm1

    cam = GradCAM(model=model, target_layers=[target_layer])
    grayscale_cam = cam(input_tensor=image_tensor.to(device))[0]

    rgb_float = original_image_rgb.astype(np.float32) / 255.0
    grayscale_cam_resized = cv2.resize(grayscale_cam, (rgb_float.shape[1], rgb_float.shape[0]))

    overlay = show_cam_on_image(rgb_float, grayscale_cam_resized, use_rgb=True)
    return overlay


def mc_dropout_uncertainty(
    model: SwinTClassifier,
    image_tensor: torch.Tensor,
    device: torch.device,
    n_passes: int = MC_DROPOUT_PASSES,
) -> dict:
    """
    Runs n_passes forward passes with dropout ACTIVE (model stays in train
    mode for dropout layers only) to estimate prediction uncertainty.
    Returns mean confidence, std deviation, and a plain-language flag.
    """
    model.train()  # activates dropout
    probs_list = []

    with torch.no_grad():
        for _ in range(n_passes):
            logits = model(image_tensor.to(device))
            probs = torch.softmax(logits, dim=1)
            probs_list.append(probs.cpu().numpy())

    model.eval()  # restore normal inference mode

    probs_array = np.stack(probs_list)          # [n_passes, 1, num_classes]
    mean_probs = probs_array.mean(axis=0)[0]     # [num_classes]
    std_probs = probs_array.std(axis=0)[0]       # [num_classes]

    top_class = int(mean_probs.argmax())
    mean_confidence = float(mean_probs[top_class])
    uncertainty = float(std_probs[top_class])

    if uncertainty > 0.15:
        plain_language = "High uncertainty — predictions varied significantly across repeated passes"
    elif uncertainty > 0.07:
        plain_language = "Moderate uncertainty — some variation across repeated passes"
    else:
        plain_language = "Low uncertainty — consistent prediction across repeated passes"

    return {
        "predicted_class_idx": top_class,
        "mean_confidence": round(mean_confidence, 4),
        "uncertainty_std": round(uncertainty, 4),
        "plain_language": plain_language,
        "n_passes": n_passes,
    }