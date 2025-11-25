import time
import numpy as np
import cv2
import mss
import keyboard

# ==========================
# CONFIG
# ==========================
MON = 1
FPS = 25
DT = 1.0 / FPS

ROI_X1, ROI_Y1 = 500, 450
ROI_X2, ROI_Y2 = 1420, 900

OUT_W, OUT_H = 160, 120

ACTION_NONE  = 0
ACTION_LEFT  = 1
ACTION_RIGHT = 2
ACTION_JUMP  = 3

record_enabled = False
terminate = False

current_action = ACTION_NONE
action_timer = 0          # тримаємо дію пару кадрів
ACTION_HOLD = 4          # скільки кадрів тримати дію

frames = []
actions = []

def set_record_toggle():
    global record_enabled
    record_enabled = not record_enabled
    print(f"[REC] {'ON' if record_enabled else 'OFF'}")

def stop_program():
    global terminate
    terminate = True
    print("[REC] terminate requested")

# ----------------------------
# HOTKEY CALLBACKS (НЕ тиснуть в гру)
# ----------------------------

def press_left(e):
    global current_action, action_timer
    current_action = ACTION_LEFT
    action_timer = ACTION_HOLD
    print("[KEY] LEFT")

def press_right(e):
    global current_action, action_timer
    current_action = ACTION_RIGHT
    action_timer = ACTION_HOLD
    print("[KEY] RIGHT")

def press_jump(e):
    global current_action, action_timer
    current_action = ACTION_JUMP
    action_timer = ACTION_HOLD
    print("[KEY] JUMP")

# ----------------------------
# MAIN
# ----------------------------

def main():
    global current_action, action_timer

    print("Recorder ready.")
    print(" r+t – toggle recording")
    print(" q+x – exit")

    keyboard.add_hotkey("r+t", set_record_toggle)
    keyboard.add_hotkey("q+x", stop_program)

    keyboard.on_press_key("left", press_left)
    keyboard.on_press_key("right", press_right)
    keyboard.on_press_key("up", press_jump)
    keyboard.on_press_key("w", press_jump)

    with mss.mss() as sct:
        last = time.time()

        while not terminate:
            now = time.time()
            if now - last < DT:
                time.sleep(0.001)
                continue
            last = now

            frame = np.array(sct.grab(sct.monitors[MON]))[:, :, :3]
            roi = frame[ROI_Y1:ROI_Y2, ROI_X1:ROI_X2]
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (OUT_W, OUT_H))

            if record_enabled:
                frames.append(small.copy())
                actions.append(current_action)

            if action_timer > 0:
                action_timer -= 1
            else:
                current_action = ACTION_NONE

        # SAVE
        if frames:
            X = np.stack(frames, axis=0)
            y = np.array(actions)
            fname = f"runner_dataset_{int(time.time())}.npz"
            np.savez_compressed(fname, X=X, y=y)
            print(f"[REC] Saved {len(X)} samples to {fname}")
        else:
            print("[REC] No data.")

if __name__ == "__main__":
    main()
