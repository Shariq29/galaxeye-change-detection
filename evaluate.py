import torch

from models.model import build_model

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = build_model()

model.load_state_dict(
    torch.load("best_model.pth")
)

model = model.to(device)

model.eval()

print("Model loaded successfully")