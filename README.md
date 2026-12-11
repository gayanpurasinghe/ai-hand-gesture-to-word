# ai-hand-gesture-to-word

Real-time webcam hand tracking, gesture-to-English word recognition, and touchless air-typing systems built with **OpenCV** and **MediaPipe Hand Landmarker** (`hand_landmarker.task`).

---

## Table of Contents

- [Overview](#overview)
- [Implemented Modes & Scripts](#implemented-modes--scripts)
- [Project Structure](#project-structure)
- [Requirements & Setup](#requirements--setup)
- [Usage](#usage)
  - [1. Verify Camera & Hand Tracking (`test_camera.py`)](#1-verify-camera--hand-tracking-test_camerapy)
  - [2. Rule-Based Gesture-to-Word Recognition (`rule_based_words.py`)](#2-rule-based-gesture-to-word-recognition-rule_based_wordspy)
  - [3. One-Hand Virtual Air Keyboard (`point_to_type_keyboard.py`)](#3-one-hand-virtual-air-keyboard-point_to_type_keyboardpy)
  - [4. Two-Hand 26-Point Hand-Map Typer (`point_to_type.py`)](#4-two-hand-26-point-hand-map-typer-point_to_typepy)
  - [5. Dual-Hand Finger-Curl Typer (`both_hands_az.py`)](#5-dual-hand-finger-curl-typer-both_hands_azpy)
- [Configuration & Customization](#configuration--customization)
- [Troubleshooting & Platform Notes](#troubleshooting--platform-notes)

---

## Overview

This project explores multiple real-time human-computer interaction approaches for converting hand landmarks and gestures from a live webcam feed into English words and typed messages:

1. **Rule-Based Word & Sequence Recognition** — Maps 5-finger binary states, wrist movement direction, and chained gesture sequences to English words.
2. **One-Hand Virtual Air Keyboard** — Renders a semi-transparent on-screen `A–Z` + control key grid navigated by a smoothed index-finger cursor and triggered by a distance-normalized pinch.
3. **Two-Hand 26-Point Hand-Map Typer** — Turns the 21 landmarks + 5 mid-palm points of the right hand into a 26-target keyboard/word pad pointed at and pinched by the left hand.
4. **Dual-Hand Finger-Curl Typer** — Maps 28 labels (`A–Z`, `SPACE`, `BACK`) across both hands' finger joints, using hand tilt to select the active joint and finger curling to type.

> **Note on ML/LSTM dependencies:** `requirements.txt` includes TensorFlow, Keras, and scikit-learn for future sequence-modeling (LSTM) extensions, while all currently implemented scripts run deterministically on MediaPipe `HandLandmarker` landmarks with zero custom training required.

---

## Implemented Modes & Scripts

| Script | Hands | Input Mechanism | Output | Key Controls |
| :--- | :---: | :--- | :--- | :--- |
| [`test_camera.py`](test_camera.py) | 1–2 | Live hand skeleton verification & camera scanner | Landmark overlay | `C` switch camera, `Q` quit |
| [`rule_based_words.py`](rule_based_words.py) | 1 (primary) | 5-finger binary shapes + wrist motion + 3-step chains | Live English word HUD | `R` reset chain, `Q` quit |
| [`point_to_type_keyboard.py`](point_to_type_keyboard.py) | 1 | Smoothed index cursor + palm-normalized thumb-index pinch | Live message banner (`A–Z`, `SPACE`, `BACK`, `CLEAR`) | On-screen keys + `Q` quit |
| [`point_to_type.py`](point_to_type.py) | 2 | Right hand = 26-point map; Left index aim + pinch | Live message (`A–Z` or 26 words) | `SPACE`, `B` back, `C` clear, `Q` quit |
| [`both_hands_az.py`](both_hands_az.py) | 2 | Left (`A–N`) & Right (`O–Z`, `SPACE`, `BACK`) tilt + curl | Live message banner | `C` clear, `Q` quit |

---

## Project Structure

```text
ai-hand-gesture-to-word/
├── test_camera.py              # Camera auto-discovery (indices 0-4) & MediaPipe landmark test
├── rule_based_words.py         # Finger-state, wrist-motion, and chained-sequence word recognizer
├── point_to_type_keyboard.py   # Single-hand semi-transparent virtual keyboard with cursor smoothing
├── point_to_type.py            # Two-hand 26-point hand-surface typer (letters or full words)
├── both_hands_az.py            # Two-hand split-screen finger-tilt & finger-curl typer
├── run.bat                     # Windows quick-launch script for rule_based_words.py via venv
├── hand_landmarker.task        # MediaPipe Hand Landmarker float16 task bundle (~7.8 MB)
├── requirements.txt            # Pinned Python dependencies
├── .gitignore
├── .gitattributes
└── README.md
```

---

## Requirements & Setup

### Prerequisites

- **OS:** Windows (scripts use `cv2.CAP_DSHOW` DirectShow capture by default; see [Troubleshooting & Platform Notes](#troubleshooting--platform-notes) for other OSes)
- **Python:** Python 3.x (developed/tested in `venv` with Python 3.14.6)
- **Hardware:** Built-in or USB webcam
- **Model File:** `hand_landmarker.task` (included in the repository root; `test_camera.py` also auto-downloads it if missing)

### Installation

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd ai-hand-gesture-to-word
   ```

2. **Create and activate a virtual environment:**

   On Windows (PowerShell):
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

   On Windows (CMD):
   ```cmd
   python -m venv venv
   venv\Scripts\activate.bat
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

   Core runtime packages used by the current scripts:
   - `opencv-python==5.1.0.95` / `opencv-contrib-python==5.1.0.95`
   - `mediapipe==1.3.0` (`mediapipe.tasks.python.vision.HandLandmarker`)

---

## Usage

Run any script from the repository root (so `MODEL_PATH = "hand_landmarker.task"` resolves correctly) with your virtual environment activated, or double-click [`run.bat`](run.bat) on Windows to launch `rule_based_words.py` directly.

### 1. Verify Camera & Hand Tracking (`test_camera.py`)

Checks camera indices `0` through `4`, downloads `hand_landmarker.task` from Google Storage if absent, and renders the 21 MediaPipe hand landmarks and skeleton connections on a mirrored feed.

```bash
python test_camera.py
```

- **`C`** — Cycle through detected cameras (when multiple cameras are available)
- **`Q`** — Quit

---

### 2. Rule-Based Gesture-to-Word Recognition (`rule_based_words.py`)

Converts the primary detected hand's 5-finger open/closed state (`[Thumb, Index, Middle, Ring, Pinky]`) into a shape code (`A–H`), tracks wrist (`landmark[0]`) displacement over a 10-frame sliding window (`threshold = 0.06`) to classify motion (`STILL`, `LEFT`, `RIGHT`, `UP`, `DOWN`), and checks both 3-step shape chains and `(shape, motion)` rules.

```bash
python rule_based_words.py
```
Or on Windows:
```cmd
run.bat
```

#### Shape Codes (`SHAPE_LETTERS`)

| Binary Bits `[T, I, M, R, P]` | Shape Code | Gesture Description |
| :---: | :---: | :--- |
| `00000` | `A` | Closed fist |
| `01000` | `B` | Index finger only |
| `01100` | `C` | Index + Middle (peace sign) |
| `01110` | `D` | Three fingers (Index + Middle + Ring) |
| `11111` | `E` | Open palm (all 5 fingers) |
| `10000` | `F` | Thumb only |
| `10001` | `G` | Thumb + Pinky (call sign) |
| `01001` | `H` | Index + Pinky |

#### Single-Shape + Motion Dictionary (`WORD_DICTIONARY`)

| Shape Code | Wrist Motion | Output Word |
| :---: | :---: | :--- |
| `A` | `STILL` | `NO` |
| `B` | `STILL` | `POINT` |
| `B` | `UP` | `SKY` |
| `B` | `DOWN` | `GROUND` |
| `C` | `STILL` | `PEACE` |
| `E` | `STILL` | `STOP` |
| `E` | `LEFT` / `RIGHT` | `HELLO` |
| `F` | `STILL` | `YES` |
| `G` | `STILL` | `CALL ME` |

#### Chained Sequence Words (`SEQUENCE_WORDS`)

Sequence matches are checked prior to single-shape rules over a 3-letter buffer (`deque(maxlen=3)` of distinct consecutive shape codes):

| Shape Sequence | Output Word |
| :--- | :--- |
| `A -> B -> E` | `OPEN DOOR` |
| `F -> C -> E` | `THANK YOU` |

- **`R`** — Clear the current chained letter sequence
- **`Q`** — Quit

---

### 3. One-Hand Virtual Air Keyboard (`point_to_type_keyboard.py`)

Uses single-hand tracking (`num_hands=1`) to avoid two-hand overlap conflicts. A semi-transparent 3-row keyboard overlay is drawn on the live feed:

- **Row 1:** `A B C D E F G H I J`
- **Row 2:** `K L M N O P Q R S T`
- **Row 3:** `U V W X Y Z SPACE BACK CLEAR`

```bash
python point_to_type_keyboard.py
```

How it works:
- **Cursor smoothing:** Index fingertip (`landmark[8]`) coordinates are smoothed with exponential smoothing (`SMOOTHING = 0.35`) to reduce hand jitter.
- **Distance-invariant pinch:** Pinch distance between thumb tip (`4`) and index tip (`8`) is normalized by palm size (wrist `0` to middle MCP `9`). A click triggers when `pinch_ratio < 0.28`, with debounce locking (`pinch_locked`) until fingers release.
- **`Q`** — Quit

---

### 4. Two-Hand 26-Point Hand-Map Typer (`point_to_type.py`)

Uses two hands simultaneously via MediaPipe `handedness`:
- **Right Hand (Target Map):** Generates 26 target points — all **21 MediaPipe hand landmarks** plus **5 mid-palm points** (midpoints between wrist `0` and knuckles `1, 5, 9, 13, 17`).
- **Left Hand (Pointer):** Index fingertip (`8`) hovers over the nearest target within `35` pixels; pinching left thumb (`4`) and left index (`8`) within `32` pixels selects the highlighted target.

```bash
python point_to_type.py
```

Color legend:
- **Yellow** — Currently hovered target
- **Magenta** — Last typed/marked target
- **Red** — Default target

Keyboard shortcuts:
- **`SPACE`** — Insert a space
- **`B`** — Backspace (delete last character)
- **`C`** — Clear typed message
- **`Q`** — Quit

---

### 5. Dual-Hand Finger-Curl Typer (`both_hands_az.py`)

Splits the screen vertically down the center (`w // 2`) and assigns each hand by wrist `x`-position (`wrist_x < 0.5` -> Left Hand, `wrist_x >= 0.5` -> Right Hand) to prevent left/right handedness label flips.

```bash
python both_hands_az.py
```

#### Finger-to-Label Mapping (28 Keys)

| Hand | Finger | Landmarks & Labels (Tip -> Mid -> Base) |
| :--- | :--- | :--- |
| **Left (`A–N`)** | Thumb | `4: A`, `3: B` |
| | Index | `8: C`, `7: D`, `6: E` |
| | Middle | `12: F`, `11: G`, `10: H` |
| | Ring | `16: I`, `15: J`, `14: K` |
| | Pinky | `20: L`, `19: M`, `18: N` |
| **Right (`O–Z`, Controls)** | Thumb | `4: O`, `3: P` |
| | Index | `8: Q`, `7: R`, `6: S` |
| | Middle | `12: T`, `11: U`, `10: V` |
| | Ring | `16: W`, `15: X`, `14: Y` |
| | Pinky | `20: Z`, `19: SPACE`, `18: BACK` |

How it works:
- **Tilt-based slot selection (`get_active_slot`):** Tilting the hand changes the vertical span (`base.y - tip.y`) of a finger (`> 0.08` selects tip, `> 0.04` selects middle joint, otherwise base joint; thumb uses `lm[4].y - lm[2].y`), highlighting the active slot in **yellow**.
- **Finger-curl trigger (`is_finger_curled`):** Curling a finger down types its active yellow label once per curl (`curl_locks` prevents repeats while held).

Keyboard shortcuts:
- **`C`** — Clear typed message
- **`Q`** — Quit

---

## Configuration & Customization

- **Switch Camera Index:**
  In `rule_based_words.py`, `point_to_type_keyboard.py`, `point_to_type.py`, and `both_hands_az.py`, set:
  ```python
  CAMERA_INDEX = 0  # Change to 1 (or another index reported by test_camera.py) for an external webcam
  ```
- **Word Mode in `point_to_type.py` & `point_to_type_keyboard.py`:**
  Replace the 26 letter labels (`POINT_LABELS` in `point_to_type.py`, or the 26 letter entries in `ROWS` in `point_to_type_keyboard.py`) with full English words and set:
  ```python
  WORD_MODE = True  # Appends a trailing space automatically after each selected word
  ```
  (`point_to_type.py` already includes a commented-out 26-word preset: `HELLO`, `I`, `AM`, `NEED`, `HELP`, `YES`, `NO`, `PLEASE`, `THANKS`, `GOOD`, `MORNING`, `WATER`, `FOOD`, `HOME`, `WORK`, `CALL`, `ME`, `OK`, `STOP`, `WAIT`, `GO`, `TODAY`, `NOW`, `SORRY`, `BYE`, `DONE`.)
- **Cursor Responsiveness (`point_to_type_keyboard.py`):**
  Adjust `SMOOTHING = 0.35` (`0.1` = smoother/slower, `0.5` = faster/more responsive) and pinch sensitivity `pinch_ratio < 0.28`.
- **Add Custom Gestures or Words (`rule_based_words.py`):**
  Extend `SHAPE_LETTERS`, `WORD_DICTIONARY`, or `SEQUENCE_WORDS` to define new finger bitmasks, directional motions, or 3-step gesture chains.

---

## Troubleshooting & Platform Notes

- **Non-Windows OS (macOS / Linux):** All scripts pass `cv2.CAP_DSHOW` to `cv2.VideoCapture(...)`, which is a Windows DirectShow backend flag. On macOS or Linux, change `cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)` to `cv2.VideoCapture(CAMERA_INDEX)`.
- **Camera not opening / black feed:** Run `python test_camera.py` first to discover working camera indices and confirm MediaPipe hand landmark detection before running the typing or word-recognition scripts.
- **Missing `hand_landmarker.task`:** Run `python test_camera.py` once with internet access to download the model automatically, or ensure you launch scripts from the project root directory where `hand_landmarker.task` resides.
- **Mirrored webcam feed:** All scripts call `cv2.flip(frame, 1)` for natural mirror interaction. Because MediaPipe processes the flipped frame, left/right handedness labels in `point_to_type.py` and `rule_based_words.py` correspond to the mirrored view.
