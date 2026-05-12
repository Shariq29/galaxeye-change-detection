import torch
from torch.utils.data import DataLoader

from datasets.dataset import BuildingDamageDataset
from models.model import build_model
from losses.losses import combined_loss
from utils.metrics import calculate_iou


# Dataset paths
train_pre = "PATH_TO_PRE"
train_post = "PATH_TO_POST"
train_mask = "PATH_TO_MASK"

val_pre = "PATH_TO_PRE"
val_post = "PATH_TO_POST"
val_mask = "PATH_TO_MASK"


# Datasets
train_dataset = BuildingDamageDataset(
    train_pre,
    train_post,
    train_mask
)

val_dataset = BuildingDamageDataset(
    val_pre,
    val_post,
    val_mask
)


# Dataloaders
train_loader = DataLoader(
    train_dataset,
    batch_size=1,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=1,
    shuffle=False
)


# Device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# Model
model = build_model()

model = model.to(device)


# Optimizer
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-4
)


# Training
num_epochs = 15

best_iou = 0


for epoch in range(num_epochs):

    model.train()

    train_loss = 0

    train_iou = 0

    for images, masks in train_loader:

        images = images.to(device)

        masks = masks.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = combined_loss(outputs, masks)

        loss.backward()

        optimizer.step()

        train_loss += loss.item()

        train_iou += calculate_iou(outputs, masks)

    avg_train_loss = train_loss / len(train_loader)

    avg_train_iou = train_iou / len(train_loader)

    print(f"\nEpoch {epoch+1}/{num_epochs}")

    print(f"Train Loss: {avg_train_loss:.4f}")

    print(f"Train IoU : {avg_train_iou:.4f}")

    # Save model
    if avg_train_iou > best_iou:

        best_iou = avg_train_iou

        torch.save(
            model.state_dict(),
            "best_model.pth"
        )

        print("Best model saved!")