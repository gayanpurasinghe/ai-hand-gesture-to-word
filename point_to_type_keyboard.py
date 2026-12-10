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

# 26 keys (A-Z) + 3 control keys arranged in 3 rows (10 keys per row)
ROWS = [
    ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"],
    ["K", "L", "M", "N", "O", "P", "Q", "R", "S", "T"],
    ["U", "V", "W", "X", "Y", "Z", "SPACE", "BACK", "CLEAR"]
]

# Optional: Replace letters above with 26 words and set WORD_MODE = True
WORD_MODE = False

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,  # Single hand only = zero two-hand overlap conflicts
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7,
)

typed_message = ""
pinch_locked = False
smooth_x, smooth_y = None, None
SMOOTHING = 0.35  # 0.1 = very smooth/slow, 0.5 = fast/responsive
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

        cursor_x, cursor_y = None, None
        is_pinching = False

        if result.hand_landmarks:
            hand = result.hand_landmarks[0]

            # Draw subtle hand skeleton
            pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand]
            for s, e in HAND_CONNECTIONS:
                cv2.line(frame, pts[s], pts[e], (0, 180, 0), 1)

            # Index tip (8) and Thumb tip (4)
            raw_x, raw_y = pts[8]
            tx, ty = pts[4]

            # Smooth cursor movement to prevent hand jitter
            if smooth_x is None:
                smooth_x, smooth_y = raw_x, raw_y
            else:
                smooth_x = int(smooth_x * (1 - SMOOTHING) + raw_x * SMOOTHING)
                smooth_y = int(smooth_y * (1 - SMOOTHING) + raw_y * SMOOTHING)

            cursor_x, cursor_y = smooth_x, smooth_y

            # Normalize pinch distance by palm size (wrist 0 to middle knuckle 9)
            # so pinching works at any distance from the camera
            palm_size = max(1.0, math.hypot(pts[0][0] - pts[9][0], pts[0][1] - pts[9][1]))
            pinch_ratio = math.hypot(raw_x - tx, raw_y - ty) / palm_size
            is_pinching = pinch_ratio < 0.28

        # Build and draw semi-transparent keyboard grid
        overlay = frame.copy()
        hovered_key = None
        margin_x = 20
        start_y = 105
        gap = 8
        key_h = 58

        for r_idx, row in enumerate(ROWS):
            num_cols = len(row)
            total_gap = gap * (num_cols - 1)
            key_w = (w - 2 * margin_x - total_gap) // num_cols
            y1 = start_y + r_idx * (key_h + gap)
            y2 = y1 + key_h

            for c_idx, label in enumerate(row):
                x1 = margin_x + c_idx * (key_w + gap)
                x2 = x1 + key_w

                is_hovered = (
                    cursor_x is not None
                    and x1 <= cursor_x <= x2
                    and y1 <= cursor_y <= y2
                )
                if is_hovered:
                    hovered_key = label
                    box_color = (0, 220, 255) if not is_pinching else (0, 255, 0)
                else:
                    box_color = (45, 45, 45)

                cv2.rectangle(overlay, (x1, y1), (x2, y2), box_color, -1)
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (200, 200, 200), 1)

                font_scale = 0.55 if len(label) > 1 else 0.75
                text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)[0]
                text_x = x1 + (key_w - text_size[0]) // 2
                text_y = y1 + (key_h + text_size[1]) // 2
                text_color = (0, 0, 0) if is_hovered else (255, 255, 255)
                cv2.putText(overlay, label, (text_x, text_y),
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, 2)

        # Blend keyboard overlay with live camera feed
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

        # Trigger key press on pinch
        if hovered_key is not None and is_pinching and not pinch_locked:
            if hovered_key == "SPACE":
                typed_message += " "
            elif hovered_key == "BACK":
                typed_message = typed_message[:-1]
            elif hovered_key == "CLEAR":
                typed_message = ""
            else:
                typed_message += (hovered_key + " ") if WORD_MODE else hovered_key
            pinch_locked = True
        elif not is_pinching:
            pinch_locked = False

        # Top live message banner
        cv2.rectangle(frame, (0, 0), (w, 85), (20, 20, 20), -1)
        cv2.putText(frame, "1-Hand Air Keyboard | Aim Index Finger + Pinch Thumb to Type | [Q] Quit",
                    (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        cv2.putText(frame, f"MESSAGE: {typed_message}_",
                    (15, 65), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

        # Draw smoothed pointer dot on top of everything
        if cursor_x is not None:
            dot_color = (0, 255, 0) if is_pinching else (0, 255, 255)
            cv2.circle(frame, (cursor_x, cursor_y), 9, dot_color, -1)
            cv2.circle(frame, (cursor_x, cursor_y), 12, (0, 0, 0), 2)

        cv2.imshow("One-Hand Virtual Keyboard", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()