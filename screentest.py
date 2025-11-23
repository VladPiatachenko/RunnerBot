import mss
import numpy as np
import cv2

with mss.mss() as sct:
    monitor = sct.monitors[1]   # головний монітор
    print("MSS detected size:", monitor)

    frame = np.array(sct.grab(monitor))
    cv2.imshow("FULL", frame)
    cv2.waitKey(0)
