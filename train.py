import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import cv2

# -----------------------------
# 1) LOAD YOUR DATASET
# -----------------------------
data = np.load("runner_dataset_1764075509.npz", allow_pickle=True)

frames = data["X"]      # кадри
actions = data["y"]     # дії


print("[INFO] Loaded dataset:", frames.shape, actions.shape)

# -----------------------------
# 2) PREPROCESSING
# -----------------------------
transform = T.Compose([
    T.ToTensor(),
    T.Resize((224, 224)),
    T.Normalize([0.5], [0.5])
])

class RunnerDataset(Dataset):
    def __init__(self, frames, actions):
        self.frames = frames
        self.actions = actions

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, idx):
        img = self.frames[idx]
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = transform(img)
        y = self.actions[idx]
        return img, y


dataset = RunnerDataset(frames, actions)
loader = DataLoader(dataset, batch_size=32, shuffle=True)

# -----------------------------
# 3) CNN MODEL
# -----------------------------
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2), nn.ReLU(),
            nn.Conv2d(16, 32, 5, stride=2), nn.ReLU(),
            nn.Conv2d(32, 64, 5, stride=2), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 25 * 25, 128), nn.ReLU(),
            nn.Linear(128, 4)  # 4 actions
        )

    def forward(self, x):
        return self.net(x)


device = "cuda" if torch.cuda.is_available() else "cpu"
model = CNN().to(device)

loss_fn = nn.CrossEntropyLoss()
opt = optim.Adam(model.parameters(), lr=1e-4)

# -----------------------------
# 4) TRAIN
# -----------------------------
EPOCHS = 10
print("[INFO] Training...")

for epoch in range(EPOCHS):
    total = 0
    correct = 0
    running_loss = 0.0

    for X, y in loader:
        X = X.to(device)
        y = y.to(device)

        opt.zero_grad()
        out = model(X)
        loss = loss_fn(out, y)
        loss.backward()
        opt.step()

        running_loss += loss.item()
        pred = torch.argmax(out, dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)

    print(f"Epoch {epoch+1}: loss={running_loss:.3f} acc={correct/total:.3f}")

# -----------------------------
# 5) SAVE MODEL
# -----------------------------
torch.save(model.state_dict(), "runner_ai_policy.pth")
print("[INFO] Saved model to runner_ai_policy.pth")
