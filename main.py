import cv2
import mediapipe as mp
import numpy as np
import evdev
from evdev import UInput, ecodes as e
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time

cap_events = {
    e.EV_REL: (e.REL_X, e.REL_Y),
    e.EV_KEY: (e.BTN_LEFT, e.BTN_RIGHT)
}
ui = UInput(cap_events, name='head-mouse', phys='head-mouse-phys')

SCREEN_W, SCREEN_H = 1920, 1080
SMOOTHING = 8
ploc_x, ploc_y = 0, 0
is_pressed = False

def callback(result, output_image, timestamp_ms):
    global ploc_x, ploc_y, is_pressed

    if result.face_landmarks:
        face_landmarks = result.face_landmarks[0]
        nose = face_landmarks[1]

        upper_lip = face_landmarks[13]
        lower_lip = face_landmarks[14]

        target_x = np.interp(nose.x, [0.3, 0.7], [0, SCREEN_W])
        target_y = np.interp(nose.y, [0.3, 0.7], [0, SCREEN_H])

        curr_x = ploc_x + (target_x - ploc_x) / SMOOTHING
        curr_y = ploc_y + (target_y - ploc_y) / SMOOTHING

        diff_x = int(curr_x - ploc_x)
        diff_y = int(curr_y - ploc_y)

        ui.write(e.EV_REL, e.REL_X, diff_x)
        ui.write(e.EV_REL, e.REL_Y, diff_y)

        ploc_x, ploc_y = curr_x, curr_y

        mouth_dist = np.hypot(upper_lip.x - lower_lip.x, upper_lip.y - lower_lip.y)

        if mouth_dist > 0.05:
            if not is_pressed:
                ui.write(e.EV_KEY, e.BTN_LEFT, 1)
                is_pressed = True
        else:
            if is_pressed:
                ui.write(e.EV_KEY, e.BTN_LEFT, 0)
                is_pressed = False

        ui.syn()

options = vision.FaceLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path='face_landmarker.task'),
    running_mode=vision.RunningMode.LIVE_STREAM,
    result_callback=callback
)

with vision.FaceLandmarker.create_from_options(options) as detector:
    cap = cv2.VideoCapture(0)

    while cap.isOpened():
        success, frame = cap.read()
        if not success: break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        timestamp = int(time.time() * 1000)
        detector.detect_async(mp_image, timestamp)

        cv2.imshow('Head Tracking Mouse', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    ui.close()
