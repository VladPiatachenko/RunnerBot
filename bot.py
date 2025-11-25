import time
import cv2
import numpy as np
import torch
import torch.nn as nn
import mss
import keyboard
import pydirectinput as pdi
import torchvision.transforms as T

# -------------------------------------------------
# 1) МОДЕЛЬ ЯК ПІД ЧАС ТРЕНУВАННЯ
# -------------------------------------------------
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2), nn.ReLU(),
            nn.Conv2d(16, 32, 5, stride=2), nn.ReLU(),
            nn.Conv2d(32, 64, 5, stride=2), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 25 * 25, 128), nn.ReLU(),
            nn.Linear(128, 4)
        )
    def forward(self, x):
        return self.net(x)

# -------------------------------------------------
# 2) ЗАВАНТАЖЕННЯ МОДЕЛІ
# -------------------------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

model = CNN().to(device)
model.load_state_dict(torch.load("runner_ai_policy.pth", map_location=device))
model.eval()

print("[INFO] Model loaded. Ready.")

# -------------------------------------------------
# 3) PREPROCESS ДЛЯ КАДРІВ
# -------------------------------------------------
transform = T.Compose([
    T.ToTensor(),
    T.Resize((224, 224)),
    T.Normalize([0.5], [0.5])
])

# -------------------------------------------------
# 4) HOTKEYS
# -------------------------------------------------
bot_enabled = False
terminate = False

def toggle():
    global bot_enabled
    bot_enabled = not bot_enabled
    print("[BOT]", "ON" if bot_enabled else "OFF")

def stop():
    global terminate
    terminate = True

keyboard.add_hotkey("v+b", toggle)
keyboard.add_hotkey("c+x", stop)

# -------------------------------------------------
# 5) MAIN LOOP
# -------------------------------------------------
def main():
    global bot_enabled

    print("AI Runner Bot ready.")
    print("v+b = toggle bot, c+x = exit")

    with mss.mss() as sct:
        monitor = sct.monitors[1]

        while not terminate:

            # screenshot
            frame = np.array(sct.grab(monitor))
            img = frame[:, :, :3]
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            if bot_enabled:
                x = transform(img).unsqueeze(0).to(device)

                with torch.no_grad():
                    logits = model(x)
                    act = torch.argmax(logits, dim=1).item()

                # 0 = nothing
                # 1 = left
                # 2 = right
                # 3 = jump

                if act == 1:
                    pdi.press("left")
                    print("[ACT] LEFT")

                elif act == 2:
                    pdi.press("right")
                    print("[ACT] RIGHT")

                elif act == 3:
                    pdi.press("space")
                    print("[ACT] JUMP")

                else:
                    print("[ACT] NONE")

            time.sleep(0.03)

    print("[BOT] terminated.")


if __name__ == "__main__":
    main()
