import math
import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

CAMERA_INDEX = 0  # Change to 1 if using external camera
MODEL_PATH = "hand_landmarker.task"

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)
]

# 14 points on Left Hand (A-N) and 14 points on Right Hand (O-Z + SPACE + BACK)
# Format: finger_name -> list of (landmark_index, label)
LEFT_HAND_MAP = {
    "Thumb":  [(4, "A"), (3, "B")],
    "Index":  [(8, "C"), (7, "D"), (6, "E")],
    "Middle": [(12, "F"), (11, "G"), (10, "H")],
    "Ring":   [(16, "I"), (15, "J"), (14, "K")],
    "Pinky":  [(20, "L"), (19, "M"), (18, "N")],
}

RIGHT_HAND_MAP = {
    "Thumb":  [(4, "O"), (3, "P")],
    "Index":  [(8, "Q"), (7, "R"), (6, "S")],
    "Middle": [(12, "T"), (11, "U"), (10, "V")],
    "Ring":   [(16, "W"), (15, "X"), (14, "Y")],
    "Pinky":  [(20, "Z"), (19, "SPACE"), (18, "BACK")],
}

# Finger tip & PIP joint indices for curl detection
FINGER_JOINTS = {
    "Thumb":  (4, 3),
    "Index":  (8, 6),
    "Middle": (12, 10),
    "Ring":   (16, 14),
    "Pinky":  (20, 18),
}


def get_active_slot(hand_landmarks, finger_name, slots):
    """Picks which landmark on the finger is active based on hand tilt angle."""
    if len(slots) == 2:
        # Thumb uses wrist-to-thumb angle
        dy = hand_landmarks[4].y - hand_landmarks[2].y
        return slots[0] if dy < 0 else slots[1]
    # 3 slots (tip, mid, base): use finger y-span to pick top, middle, or lower dot
    tip_idx, base_idx = FINGER_JOINTS[finger_name]
    span = hand_landmarks[base_idx].y - hand_landmarks[tip_idx].y
    if span > 0.08:
        return slots[0]  # Tip
    elif span > 0.04:
        return slots[1]  # Middle joint
    return slots[2]      # Base joint


def is_finger_curled(hand_landmarks, finger_name, side):
    """Returns True when the user bends/curls that finger down to mark its letter."""
    tip_idx, pip_idx = FINGER_JOINTS[finger_name]
    if finger_name == "Thumb":
        if side == "Left":
            return hand_landmarks[tip_idx].x < hand_landmarks[pip_idx].x
        return hand_landmarks[tip_idx].x > hand_landmarks[pip_idx].x
    return hand_landmarks[tip_idx].y > hand_landmarks[pip_idx].y


base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7,
)

typed_message = ""
last_marked_label = None
curl_locks = {}  # Tracks per-(side, finger) lock so holding a curl types once
start_time = time.time()

cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

with vision.HandLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect_for_video(mp_image, int((time.time() - start_time) * 1000))

        # Split divider line so Left & Right hands stay cleanly separated
        cv2.line(frame, (w // 2, 95), (w // 2, h), (90, 90, 90), 1)
        cv2.putText(frame, "LEFT HAND (A - N)", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 2)
        cv2.putText(frame, "RIGHT HAND (O - Z + SPACE)", (w // 2 + 20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 2)

        if result.hand_landmarks and result.handedness:
            for landmarks, handedness_list in zip(result.hand_landmarks, result.handedness):
                # Assign hand by screen half (left side vs right side) to avoid label flips
                wrist_x = landmarks[0].x
                side = "Left" if wrist_x < 0.5 else "Right"
                hand_map = LEFT_HAND_MAP if side == "Left" else RIGHT_HAND_MAP

                # Draw skeleton
                pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
                for s, e in HAND_CONNECTIONS:
                    cv2.line(frame, pts[s], pts[e], (0, 200, 0), 2)

                for finger_name, slots in hand_map.items():
                    active_lm, active_label = get_active_slot(landmarks, finger_name, slots)
                    curled = is_finger_curled(landmarks, finger_name, side)
                    lock_key = (side, finger_name)

                    # Trigger mark when finger curls down
                    if curled and not curl_locks.get(lock_key, False):
                        if active_label == "SPACE":
                            typed_message += " "
                        elif active_label == "BACK":
                            typed_message = typed_message[:-1]
                        else:
                            typed_message += active_label
                        last_marked_label = active_label
                        curl_locks[lock_key] = True
                    elif not curled:
                        curl_locks[lock_key] = False

                    # Draw every assigned landmark point and its letter on the hand
                    for lm_idx, label in slots:
                        cx, cy = pts[lm_idx]
                        if label == last_marked_label:
                            color, radius = (255, 0, 255), 8   # Magenta = last marked
                        elif lm_idx == active_lm:
                            color, radius = (0, 255, 255), 7   # Yellow = ready to mark
                        else:
                            color, radius = (0, 0, 255), 5     # Red = standby

                        cv2.circle(frame, (cx, cy), radius, color, -1)
                        cv2.putText(frame, label, (cx + 6, cy - 4),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        # Top message bar
        cv2.rectangle(frame, (0, 0), (w, 90), (20, 20, 20), -1)
        marked_text = last_marked_label if last_marked_label else "-"
        cv2.putText(frame, f"Last Marked: [{marked_text}] | Curl finger down to mark | [C]=Clear [Q]=Quit",
                    (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        cv2.putText(frame, f"MESSAGE: {typed_message}_",
                    (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

        cv2.imshow("Both Hands A-Z + SPACE Typer", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("c"):
            typed_message = ""
            last_marked_label = None
        elif key == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()