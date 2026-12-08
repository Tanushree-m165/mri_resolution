
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.dataset import MRIDataset
from models.proposed_model import ProposedSR

# ---------------------------------------
# CONFIGURATION
# ---------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device, flush=True)

TRAIN_IMAGES = 300
EPOCHS = 50
BATCH_SIZE = 4
LEARNING_RATE = 0.0001

CHECKPOINT_DIR = os.path.join(ROOT, "checkpoints")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

BEST_CHECKPOINT = os.path.join(
    CHECKPOINT_DIR, "mri_model_improved.pth"
)

# ---------------------------------------
# DATASETS
# ---------------------------------------

train_dataset = MRIDataset(
    os.path.join(ROOT, "data", "train")
)

train_dataset = Subset(
    train_dataset,
    range(min(TRAIN_IMAGES, len(train_dataset)))
)

valid_dataset = MRIDataset(
    os.path.join(ROOT, "data", "valid")
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Training images:", len(train_dataset))
print("Validation images:", len(valid_dataset))

if len(valid_dataset) == 0:
    raise ValueError("Validation folder is empty!")

# ---------------------------------------
# MODEL
# ---------------------------------------

model = ProposedSR(
    scale=4,
    channels=32
).to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=5
)

pixel_loss = nn.L1Loss()

# ---------------------------------------
# SOBEL EDGE LOSS
# ---------------------------------------

sobel_x = torch.tensor(
    [[-1, 0, 1],
     [-2, 0, 2],
     [-1, 0, 1]],
    dtype=torch.float32,
    device=device
).view(1, 1, 3, 3)

sobel_y = sobel_x.transpose(2, 3)


def edge_loss(prediction, target):

    pred_x = F.conv2d(prediction, sobel_x, padding=1)
    pred_y = F.conv2d(prediction, sobel_y, padding=1)

    target_x = F.conv2d(target, sobel_x, padding=1)
    target_y = F.conv2d(target, sobel_y, padding=1)

    return (
        pixel_loss(pred_x, target_x) +
        pixel_loss(pred_y, target_y)
    )


# ---------------------------------------
# VALIDATION
# ---------------------------------------

def validate():

    model.eval()
    total_loss = 0

    with torch.no_grad():

        for low_res, high_res in valid_loader:

            low_res = low_res.to(device)
            high_res = high_res.to(device)

            output = model(low_res)

            loss = (
                pixel_loss(output, high_res)
                + 0.05 * edge_loss(output, high_res)
            )

            total_loss += loss.item()

    return total_loss / len(valid_loader)


# ---------------------------------------
# TRAINING
# ---------------------------------------

best_loss = float("inf")

for epoch in range(EPOCHS):

    model.train()
    total_loss = 0

    print(f"\nEpoch {epoch + 1}/{EPOCHS}", flush=True)

    for step, (low_res, high_res) in enumerate(train_loader, 1):

        low_res = low_res.to(device)
        high_res = high_res.to(device)

        optimizer.zero_grad()

        output = model(low_res)

        pixel = pixel_loss(output, high_res)
        edge = edge_loss(output, high_res)

        loss = pixel + 0.05 * edge

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if step % 15 == 0 or step == len(train_loader):
            print(
                f"Batch {step}/{len(train_loader)} "
                f"| Loss: {loss.item():.5f}",
                flush=True
            )

    train_loss = total_loss / len(train_loader)
    val_loss = validate()

    scheduler.step(val_loss)

    print(f"Training Loss: {train_loss:.5f}")
    print(f"Validation Loss: {val_loss:.5f}")
    print(f"Learning Rate: {optimizer.param_groups[0]['lr']:.7f}")

    if val_loss < best_loss:

        best_loss = val_loss

        torch.save(
            model.state_dict(),
            BEST_CHECKPOINT
        )

        print("Best improved model saved!", flush=True)

print("\nTraining completed!")
print("Best validation loss:", best_loss)
print("Checkpoint:", BEST_CHECKPOINT)
