
import os
import sys
import torch
import numpy as np

from torch.utils.data import DataLoader, Subset
from torch.nn import functional as F
from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.dataset import MRIDataset
from models.proposed_model import ProposedSR


# ---------------------------------------
# CONFIGURATION
# ---------------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

TEST_IMAGES = 100

OLD_CHECKPOINT = os.path.join(
    ROOT, "checkpoints", "mri_model.pth"
)

NEW_CHECKPOINT = os.path.join(
    ROOT, "checkpoints", "mri_model_improved.pth"
)


# ---------------------------------------
# LOAD TEST DATASET
# ---------------------------------------

dataset = MRIDataset(
    os.path.join(ROOT, "data", "test")
)

test_dataset = Subset(
    dataset,
    range(min(TEST_IMAGES, len(dataset)))
)

loader = DataLoader(
    test_dataset,
    batch_size=1,
    shuffle=False,
    num_workers=0
)

print("Test images:", len(test_dataset))


# ---------------------------------------
# EVALUATION FUNCTION
# ---------------------------------------

def evaluate_model(checkpoint_path):

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    model = ProposedSR(
        scale=4,
        channels=32
    ).to(device)

    state_dict = torch.load(
        checkpoint_path,
        map_location=device
    )

    model.load_state_dict(state_dict)
    model.eval()

    psnr_scores = []
    ssim_scores = []

    with torch.no_grad():

        for low_res, high_res in loader:

            low_res = low_res.to(device)

            output = model(low_res)

            prediction = (
                output.squeeze().cpu().numpy()
            )

            target = (
                high_res.squeeze().numpy()
            )

            prediction = np.clip(
                prediction, 0, 1
            )

            target = np.clip(
                target, 0, 1
            )

            psnr_scores.append(
                peak_signal_noise_ratio(
                    target,
                    prediction,
                    data_range=1.0
                )
            )

            ssim_scores.append(
                structural_similarity(
                    target,
                    prediction,
                    data_range=1.0
                )
            )

    return (
        np.mean(psnr_scores),
        np.mean(ssim_scores)
    )


# ---------------------------------------
# BICUBIC BASELINE
# ---------------------------------------

bicubic_psnr = []
bicubic_ssim = []

with torch.no_grad():

    for low_res, high_res in loader:

        bicubic = F.interpolate(
            low_res,
            scale_factor=4,
            mode="bicubic",
            align_corners=False
        )

        prediction = bicubic.squeeze().numpy()
        target = high_res.squeeze().numpy()

        prediction = np.clip(prediction, 0, 1)
        target = np.clip(target, 0, 1)

        bicubic_psnr.append(
            peak_signal_noise_ratio(
                target, prediction, data_range=1.0
            )
        )

        bicubic_ssim.append(
            structural_similarity(
                target, prediction, data_range=1.0
            )
        )


# ---------------------------------------
# COMPARE BOTH MODELS
# ---------------------------------------

print("\nEvaluating existing model...")
old_psnr, old_ssim = evaluate_model(
    OLD_CHECKPOINT
)

print("Evaluating improved 50-epoch model...")
new_psnr, new_ssim = evaluate_model(
    NEW_CHECKPOINT
)


# ---------------------------------------
# DISPLAY RESULTS
# ---------------------------------------

print("\n========== MODEL COMPARISON ==========")

print("\nBicubic")
print(f"PSNR: {np.mean(bicubic_psnr):.4f}")
print(f"SSIM: {np.mean(bicubic_ssim):.4f}")

print("\nExisting Model")
print(f"PSNR: {old_psnr:.4f}")
print(f"SSIM: {old_ssim:.4f}")

print("\nImproved 50-Epoch Model")
print(f"PSNR: {new_psnr:.4f}")
print(f"SSIM: {new_ssim:.4f}")

print("\n========== IMPROVEMENT ==========")
print(f"PSNR change: {new_psnr - old_psnr:+.4f}")
print(f"SSIM change: {new_ssim - old_ssim:+.4f}")

print("\nEvaluation completed!")
