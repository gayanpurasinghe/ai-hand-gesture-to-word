import os
import time
import urllib.request
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "hand_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

if not os.path.exists(MODEL_PATH):
    print("Downloading hand_landmarker.task model...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)
]

def find_available_cameras(max_to_test=5):
    available = []
    for idx in range(max_to_test):
        temp_cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if temp_cap.isOpened():
            ret, _ = temp_cap.read()
            if ret:
                available.append(idx)
            temp_cap.release()
    return available

cameras = find_available_cameras()
if not cameras:
    raise RuntimeError("No working cameras found.")

print(f"Detected camera indices: {cameras}")
current_pos = 0
cap = cv2.VideoCapture(cameras[current_pos], cv2.CAP_DSHOW)

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7,
)

start_time = time.time()

with vision.HandLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("Failed to grab frame.")
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int((time.time() - start_time) * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        if result.hand_landmarks:
            h, w, _ = frame.shape
            for hand_landmarks in result.hand_landmarks:
                points = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]
                for start_idx, end_idx in HAND_CONNECTIONS:
                    cv2.line(frame, points[start_idx], points[end_idx], (0, 255, 0), 2)
                for x, y in points:
                    cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)

        # Show active camera index on screen
        cv2.putText(
            frame,
            f"Camera {cameras[current_pos]} | Press 'C' to switch, 'Q' to quit",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2,
        )

        cv2.imshow("Hand Tracking Test", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("c") and len(cameras) > 1:
            cap.release()
            current_pos = (current_pos + 1) % len(cameras)
            cap = cv2.VideoCapture(cameras[current_pos], cv2.CAP_DSHOW)
            print(f"Switched to camera {cameras[current_pos]}")
        elif key == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()