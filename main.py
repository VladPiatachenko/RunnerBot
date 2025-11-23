import time
import cv2
import numpy as np
import pyautogui
import keyboard
bot_enabled = False
terminate = False

def toggle_bot():
    global bot_enabled
    bot_enabled = not bot_enabled
    print("BOT:", "ON" if bot_enabled else "OFF")

def stop_bot():
    global terminate
    terminate = True
    print("BOT terminated")

keyboard.add_hotkey("ctrl+shift+b", toggle_bot)
keyboard.add_hotkey("ctrl+shift+x", stop_bot)


def press_jump(direction):
    if direction == "left":
        keyboard.press("a")
        keyboard.press("space")
        time.sleep(0.08)
        keyboard.release("space")
        keyboard.release("a")

    elif direction == "right":
        keyboard.press("d")
        keyboard.press("space")
        time.sleep(0.08)
        keyboard.release("space")
        keyboard.release("d")

    else:  # center
        keyboard.press_and_release("space")


def detect_next_platform(gray_frame):
    h, w = gray_frame.shape

    # беремо лише передню частину
    scan = gray_frame[int(h*0.55):int(h*0.95), :]

    third = w // 3
    left = scan[:, :third]
    center = scan[:, third:2*third]
    right = scan[:, 2*third:]

    # яскравість
    L = np.mean(left)
    C = np.mean(center)
    R = np.mean(right)

    values = {"left": L, "center": C, "right": R}

    # наступна платформа там, де найбільша світлість
    direction = max(values, key=values.get)

    return direction


def main():

    print("Runnerbot started")
    print("CTRL+SHIFT+B to start")
    print("CTRL+SHIFT+X to quit")

    screen_w, screen_h = pyautogui.size()
    cx = screen_w // 2
    cy = screen_h // 2

    # регіон зору перед гравцем
    region = (
        cx - 200,
        cy - 100,
        400,
        250
    )

    while not terminate:
        if not bot_enabled:
            time.sleep(0.05)
            continue

        # screenshot перед персонажем
        img = pyautogui.screenshot(region=region)
        frame = cv2.cvtColor(np.array(img), cv2.COLOR_BGR2GRAY)

        direction = detect_next_platform(frame)
        press_jump(direction)

        time.sleep(0.05)

    print("Exit bot")


if __name__ == "__main__":
    main()
