import time
from collections import deque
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

# 1. Assign friendly letter codes (A, B, C, D, E, F...) to 5-finger states (Thumb, Index, Middle, Ring, Pinky)
SHAPE_LETTERS = {
    "00000": "A",  # Closed fist
    "01000": "B",  # Index finger only
    "01100": "C",  # Index + Middle (peace sign)
    "01110": "D",  # Three fingers
    "11111": "E",  # Open palm (all 5 fingers)
    "10000": "F",  # Thumb only
    "10001": "G",  # Thumb + Pinky (call sign)
    "01001": "H",  # Index + Pinky
}

# 2. Map (Shape_Letter, Movement_Direction) -> English Word 
WORD_DICTIONARY = {
    ("A", "STILL"): "NO",
    ("B", "STILL"): "POINT",
    ("B", "UP"):    "SKY",
    ("B", "DOWN"):  "GROUND",
    ("C", "STILL"): "PEACE",
    ("E", "STILL"): "STOP",
    ("E", "LEFT"):  "HELLO",
    ("E", "RIGHT"): "HELLO",
    ("F", "STILL"): "YES",
    ("G", "STILL"): "CALL ME",
}

# 3. Map multi-step letter combinations -> English Words (e.g., doing A then B then E)
SEQUENCE_WORDS = {
    ("A", "B", "E"): "OPEN DOOR",
    ("F", "C", "E"): "THANK YOU",
}


def get_finger_bits(hand_landmarks, handedness_label):
    """Returns a 5-character string like '01100' for [Thumb, Index, Middle, Ring, Pinky]."""
    bits = []

    # Thumb: compare tip (4) vs IP joint (3) horizontally based on Left vs Right hand
    if handedness_label == "Right":
        thumb_open = hand_landmarks[4].x < hand_landmarks[3].x
    else:
        thumb_open = hand_landmarks[4].x > hand_landmarks[3].x
    bits.append("1" if thumb_open else "0")

    # Other 4 fingers: tip y < PIP joint y means finger is pointing up (y=0 is top of image)
    for tip_idx, pip_idx in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        bits.append("1" if hand_landmarks[tip_idx].y < hand_landmarks[pip_idx].y else "0")

    return "".join(bits)


def get_movement_direction(wrist_history, threshold=0.06):
    """Compares current wrist (landmark 0) position to 10 frames ago."""
    if len(wrist_history) < 10:
        return "STILL"
    old_x, old_y = wrist_history[0]
    cur_x, cur_y = wrist_history[-1]
    dx = cur_x - old_x
    dy = cur_y - old_y

    if abs(dx) < threshold and abs(dy) < threshold:
        return "STILL"
    if abs(dx) > abs(dy):
        return "RIGHT" if dx > 0 else "LEFT"
    return "DOWN" if dy > 0 else "UP"


base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7,
)

wrist_history = deque(maxlen=10)
letter_sequence = deque(maxlen=3)
last_added_letter = None
start_time = time.time()

cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

with vision.HandLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect_for_video(mp_image, int((time.time() - start_time) * 1000))

        detected_word = "---"
        status_text = "Show hand..."

        if result.hand_landmarks and result.handedness:
            h, w, _ = frame.shape
            for hand_landmarks in result.hand_landmarks:
                points = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]
                for s, e in HAND_CONNECTIONS:
                    cv2.line(frame, points[s], points[e], (0, 255, 0), 2)
                for x, y in points:
                    cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)

            # Read primary hand state and motion
            primary_hand = result.hand_landmarks[0]
            hand_label = result.handedness[0][0].category_name
            bits = get_finger_bits(primary_hand, hand_label)
            shape_letter = SHAPE_LETTERS.get(bits, bits)

            wrist_history.append((primary_hand[0].x, primary_hand[0].y))
            motion = get_movement_direction(wrist_history)

            # Record distinct letter transitions for chained word codes (e.g., A -> B -> E)
            if shape_letter in SHAPE_LETTERS.values() and shape_letter != last_added_letter:
                letter_sequence.append(shape_letter)
                last_added_letter = shape_letter

            # Check chained sequence first, then single (shape + motion) rule
            seq_tuple = tuple(letter_sequence)
            if seq_tuple in SEQUENCE_WORDS:
                detected_word = SEQUENCE_WORDS[seq_tuple]
            elif (shape_letter, motion) in WORD_DICTIONARY:
                detected_word = WORD_DICTIONARY[(shape_letter, motion)]

            status_text = f"Bits: {bits} | Code: {shape_letter} | Motion: {motion} | Chain: {'-'.join(seq_tuple)}"
        else:
            wrist_history.clear()
            last_added_letter = None

        # Display live HUD
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 105), (20, 20, 20), -1)
        cv2.putText(frame, status_text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        cv2.putText(frame, f"WORD: {detected_word}", (15, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

        cv2.imshow("Rule-Based Hand Code to English Word", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("r"):
            letter_sequence.clear()
            last_added_letter = None
        elif key == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()