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

# 26 entries (0..25): Edit these to switch between Letters (A-Z) or full English Words!
POINT_LABELS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
    "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T",
    "U", "V", "W", "X", "Y", "Z"
]

# full words instead of single letters!
# POINT_LABELS = [
#     "HELLO", "I", "AM", "NEED", "HELP", "YES", "NO", "PLEASE", "THANKS", "GOOD",
#     "MORNING", "WATER", "FOOD", "HOME", "WORK", "CALL", "ME", "OK", "STOP", "WAIT",
#     "GO", "TODAY", "NOW", "SORRY", "BYE", "DONE"
# ]

# Set True when POINT_LABELS contains full words (adds a space automatically after each word)
WORD_MODE = False


def get_26_target_points(hand_landmarks, w, h):
    """Returns 26 pixel (x, y) coordinates: 21 MediaPipe points + 5 mid-palm points."""
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]
    wx, wy = pts[0]
    for knuckle_idx in [1, 5, 9, 13, 17]:
        kx, ky = pts[knuckle_idx]
        pts.append((int((wx + kx) / 2), int((wy + ky) / 2)))
    return pts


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
pinch_locked = False
last_marked_idx = None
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

        target_hand = None
        pointer_hand = None

        # Separate Right hand (26-point keyboard) and Left hand (pointer)
        if result.hand_landmarks and result.handedness:
            for landmarks, handedness_list in zip(result.hand_landmarks, result.handedness):
                side = handedness_list[0].category_name
                if side == "Right":
                    target_hand = landmarks
                elif side == "Left":
                    pointer_hand = landmarks

        hovered_idx = None
        is_pinching = False

        # 1. Draw the 26-point target map on the Right hand
        if target_hand:
            for s, e in HAND_CONNECTIONS:
                p1 = (int(target_hand[s].x * w), int(target_hand[s].y * h))
                p2 = (int(target_hand[e].x * w), int(target_hand[e].y * h))
                cv2.line(frame, p1, p2, (0, 200, 0), 2)

            targets_26 = get_26_target_points(target_hand, w, h)

            # 2. Check Left hand index tip (8) distance to each of the 26 points
            if pointer_hand:
                px, py = int(pointer_hand[8].x * w), int(pointer_hand[8].y * h)
                tx, ty = int(pointer_hand[4].x * w), int(pointer_hand[4].y * h)

                # Draw pointer cursor on left index fingertip
                cv2.circle(frame, (px, py), 10, (255, 255, 0), 2)

                # Find closest point within 35 pixels
                best_dist = 35
                for idx, (cx, cy) in enumerate(targets_26):
                    dist = math.hypot(px - cx, py - cy)
                    if dist < best_dist:
                        best_dist = dist
                        hovered_idx = idx

                # Pinch detection: Left thumb tip (4) touches Left index tip (8)
                pinch_dist = math.hypot(px - tx, py - ty)
                is_pinching = pinch_dist < 32

            # Draw all 26 labeled dots on the target hand
            for idx, (cx, cy) in enumerate(targets_26):
                if idx == hovered_idx:
                    color = (0, 255, 255)  # Yellow highlight when hovered
                    radius = 9
                elif idx == last_marked_idx:
                    color = (255, 0, 255)  # Magenta for last marked point
                    radius = 7
                else:
                    color = (0, 0, 255)    # Red default
                    radius = 5

                cv2.circle(frame, (cx, cy), radius, color, -1)
                cv2.putText(frame, POINT_LABELS[idx], (cx + 6, cy - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        # 3. Trigger selection when pinching while hovering over a point
        if hovered_idx is not None and is_pinching and not pinch_locked:
            token = POINT_LABELS[hovered_idx]
            typed_message += (token + " ") if WORD_MODE else token
            last_marked_idx = hovered_idx
            pinch_locked = True  # Prevent rapid duplicate typing while holding pinch
        elif not is_pinching:
            pinch_locked = False

        # 4. Top message banner & controls
        cv2.rectangle(frame, (0, 0), (w, 95), (25, 25, 25), -1)
        hovered_text = POINT_LABELS[hovered_idx] if hovered_idx is not None else "-"
        cv2.putText(frame, f"Hover: [{hovered_text}] | Pinch Left Thumb+Index to Type | [SPACE]=Space [B]=Back [C]=Clear [Q]=Quit",
                    (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.putText(frame, f"MESSAGE: {typed_message}_",
                    (12, 72), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

        cv2.imshow("26-Point Hand Message Typer", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            typed_message += " "
        elif key == ord("b"):
            typed_message = typed_message[:-1]
        elif key == ord("c"):
            typed_message = ""
            last_marked_idx = None
        elif key == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()