"""
Sign-Controlled Motor System (with Face Auth)
===============================================
Controls motors via hand gestures detected through webcam.
Only works after face authentication.

Setup (one-time):
  1. python register_face.py       → registers your face
  2. python record_gesture_1.py    → trains YoYo + OK gestures

Run:
  python main_1.py

Signs:
  "1"        → Select Motor 1
  "2"        → Select Motor 2
  "3"        → Select Motor 3
  OK sign    → Lock/confirm selected motor (toggles ON/OFF)
  YoYo       → Rotate ALL motors simultaneously
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import os
import platform
import pickle

# Auto-detect Raspberry Pi vs Desktop
IS_RASPBERRY_PI = os.path.exists("/proc/device-tree/model")
if IS_RASPBERRY_PI:
    from motor_gpio import MotorController as MotorDriver
    print("[SYSTEM] Running on Raspberry Pi — using real GPIO")
else:
    from motor_sim import MotorSimulator as MotorDriver
    print("[SYSTEM] Running on Desktop — using motor simulator")

# ─── CONFIG ───────────────────────────────────────────────────────────────────
FRAME_WIDTH       = 640
FRAME_HEIGHT      = 480
GESTURE_HOLD_SEC  = 0.6     # seconds to hold sign before it triggers
GESTURE_MODEL     = "gesture_model.pkl"
FACE_MODEL        = "face_model.yml"
FACE_LABELS       = "face_labels.pkl"
CONFIDENCE_THRESH = 0.80    # SVM confidence to accept gesture
FACE_CONFIDENCE   = 120     # LBPH threshold (lower = stricter, higher = more lenient)
CASCADE_PATH      = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
# ──────────────────────────────────────────────────────────────────────────────

mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles  = mp.solutions.drawing_styles


# ─── RULE-BASED GESTURE LOGIC ─────────────────────────────────────────────────

def fingers_up(landmarks):
    """
    Returns a list of booleans [thumb, index, middle, ring, pinky]
    True = finger is extended/up.
    """
    tips   = [4, 8, 12, 16, 20]
    bases  = [2, 5,  9, 13, 17]
    up     = []

    # Thumb: compare x axis (left/right) instead of y
    if landmarks[tips[0]].x < landmarks[bases[0]].x:
        up.append(True)
    else:
        up.append(False)

    # Other four fingers: tip y < base y means finger is up (y increases downward)
    for i in range(1, 5):
        up.append(landmarks[tips[i]].y < landmarks[bases[i]].y)

    return up   # [thumb, index, middle, ring, pinky]


def detect_rule_based(landmarks):
    """
    Returns the detected gesture name or None.
    Handles: ONE, TWO, THREE (rule-based only)
    """
    up = fingers_up(landmarks)
    # up = [thumb, index, middle, ring, pinky]

    # ONE — only index up
    if up[1] and not up[2] and not up[3] and not up[4]:
        return "ONE"

    # TWO — index + middle up, rest down
    if up[1] and up[2] and not up[3] and not up[4]:
        return "TWO"

    # THREE — index + middle + ring up
    if up[1] and up[2] and up[3] and not up[4]:
        return "THREE"

    return None


# ─── LANDMARK FEATURE EXTRACTION (for SVM) ────────────────────────────────────

def extract_features(landmarks):
    """
    Flatten 21 landmarks into a normalised 1D feature vector.
    Normalised relative to wrist so position-invariant.
    """
    wrist = landmarks[0]
    pts   = []
    for lm in landmarks:
        pts.append(lm.x - wrist.x)
        pts.append(lm.y - wrist.y)
        pts.append(lm.z - wrist.z)
    return np.array(pts, dtype=np.float32)


# ─── LOAD MODELS ──────────────────────────────────────────────────────────────

def load_gesture_model():
    if os.path.exists(GESTURE_MODEL):
        with open(GESTURE_MODEL, "rb") as f:
            model = pickle.load(f)
        print(f"[INFO] Gesture model loaded from {GESTURE_MODEL}")
        return model
    print("[WARN] No gesture model found. Run record_gesture_1.py to train it.")
    return None


def load_face_model():
    if os.path.exists(FACE_MODEL) and os.path.exists(FACE_LABELS):
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read(FACE_MODEL)
        with open(FACE_LABELS, "rb") as f:
            labels = pickle.load(f)
        print(f"[INFO] Face model loaded from {FACE_MODEL}")
        return recognizer, labels
    print("[WARN] No face model found. Run register_face.py first.")
    return None, None


# ─── FACE AUTHENTICATION ─────────────────────────────────────────────────────

def face_auth_gate(face_recognizer, face_labels, face_cascade):
    """
    Blocks until the authorized user's face is detected consistently.
    Requires REQUIRED_MATCHES consecutive successful matches.
    Returns True when authenticated, False if user quits.
    """
    REQUIRED_MATCHES = 10  # consecutive frames needed

    if face_recognizer is None:
        print("[WARN] No face model — skipping face auth.")
        return True

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    # Let camera warm up
    for _ in range(5):
        cap.read()

    print("\n[AUTH] Face authentication required...")
    print(f"  Need {REQUIRED_MATCHES} consecutive matches.")
    print("  Look at the camera. Press Q to quit.\n")

    match_streak = 0
    authenticated = False

    while not authenticated:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Camera not accessible.")
            break

        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = frame.shape[:2]

        # Dark overlay header
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 90), (10, 10, 15), -1)
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)

        detected = face_cascade.detectMultiScale(
            gray, scaleFactor=1.3, minNeighbors=5, minSize=(100, 100)
        )

        status_text = "SCANNING — no face detected"
        status_color = (0, 180, 255)
        face_matched = False

        for (x, y, fw, fh) in detected:
            face_roi = gray[y:y+fh, x:x+fw]
            face_roi = cv2.resize(face_roi, (200, 200))

            label, confidence = face_recognizer.predict(face_roi)

            # Show confidence on screen
            conf_text = f"Conf: {confidence:.0f}"
            cv2.putText(frame, conf_text, (x, y + fh + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            if confidence < FACE_CONFIDENCE and label in face_labels:
                face_matched = True
                cv2.rectangle(frame, (x, y), (x+fw, y+fh), (50, 220, 100), 3)
                cv2.putText(frame, "MATCH", (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (50, 220, 100), 2)
                status_text = f"VERIFYING... ({match_streak + 1}/{REQUIRED_MATCHES})"
                status_color = (50, 220, 100)
            else:
                cv2.rectangle(frame, (x, y), (x+fw, y+fh), (50, 50, 220), 3)
                cv2.putText(frame, "NO MATCH", (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (50, 50, 220), 2)
                status_text = f"DENIED (conf: {confidence:.0f})"
                status_color = (50, 50, 220)
            break  # Only process first detected face

        # Update match streak
        if face_matched:
            match_streak += 1
        else:
            match_streak = 0

        # Check if enough consecutive matches
        if match_streak >= REQUIRED_MATCHES:
            authenticated = True
            status_text = "ACCESS GRANTED"
            status_color = (50, 220, 100)

        # Title bar
        cv2.putText(frame, "FACE AUTH", (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 220, 180), 2)
        cv2.putText(frame, status_text, (15, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

        # Match progress bar
        progress = match_streak / REQUIRED_MATCHES
        bar_w = int((w - 40) * progress)
        cv2.rectangle(frame, (20, 75), (w - 20, 85), (40, 40, 40), -1)
        if bar_w > 0:
            bar_color = (50, 220, 100) if progress >= 1.0 else (0, 220, 180)
            cv2.rectangle(frame, (20, 75), (20 + bar_w, 85), bar_color, -1)

        # Scanning animation border
        if not authenticated:
            t = int(time.time() * 4) % 4
            border_color = (0, 180, 255) if t % 2 == 0 else (0, 100, 180)
            cv2.rectangle(frame, (2, 2), (w-3, h-3), border_color, 2)

        cv2.imshow("Sign Motor Control", frame)

        if authenticated:
            # Show success for a moment
            cv2.putText(frame, "ACCESS GRANTED", (w // 2 - 140, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (50, 220, 100), 3)
            cv2.imshow("Sign Motor Control", frame)
            cv2.waitKey(2000)
            break

        if cv2.waitKey(1) & 0xFF == ord("q"):
            cap.release()
            cv2.destroyAllWindows()
            return False

    cap.release()
    cv2.destroyAllWindows()
    time.sleep(1)  # Give camera time to release on Windows
    print("[AUTH] Face authenticated — ACCESS GRANTED")
    return True


# ─── GESTURE DEBOUNCE STATE ───────────────────────────────────────────────────

class GestureDebouncer:
    """
    Only triggers a gesture after it's held consistently for GESTURE_HOLD_SEC.
    Prevents accidental flickering triggers.
    """
    def __init__(self, hold_seconds=GESTURE_HOLD_SEC):
        self.hold_seconds  = hold_seconds
        self.current       = None
        self.start_time    = None
        self.triggered     = False

    def update(self, gesture):
        now = time.time()

        if gesture != self.current:
            self.current    = gesture
            self.start_time = now
            self.triggered  = False
            return None

        if self.triggered:
            return None

        if gesture and (now - self.start_time) >= self.hold_seconds:
            self.triggered = True
            return gesture

        return None


# ─── OVERLAY DRAWING ──────────────────────────────────────────────────────────

COLORS = {
    "bg_dark"  : (15,  15,  20),
    "accent"   : (0,   220, 180),
    "warn"     : (0,   160, 255),
    "ok"       : (50,  220, 100),
    "inactive" : (80,  80,  80),
    "white"    : (255, 255, 255),
    "red"      : (50,  50,  220),
}

def draw_overlay(frame, motors, selected, gesture_raw, gesture_confirmed, hold_progress):
    h, w = frame.shape[:2]

    # Semi-transparent dark sidebar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (220, h), (10, 10, 15), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # Title
    cv2.putText(frame, "SIGN MOTOR", (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLORS["accent"], 2)
    cv2.putText(frame, "CONTROL", (10, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLORS["accent"], 2)

    cv2.line(frame, (10, 68), (210, 68), COLORS["accent"], 1)

    # Servo status blocks
    for i, motor in enumerate(motors):
        y = 90 + i * 70
        is_sel = (i == selected)

        color = COLORS["ok"] if motor["on"] else (COLORS["warn"] if is_sel else COLORS["inactive"])

        cv2.rectangle(frame, (10, y), (210, y + 55), color, 2 if is_sel else 1)

        angle  = motor["angle"]
        status = f"{angle}° ACTIVE" if motor["on"] else ("SELECTED" if is_sel else f"{angle}° NEUTRAL")
        cv2.putText(frame, f"Servo {i+1}", (20, y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
        cv2.putText(frame, status, (20, y + 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 1)

    # Current gesture
    cv2.line(frame, (10, h - 120), (210, h - 120), COLORS["inactive"], 1)
    cv2.putText(frame, "GESTURE:", (10, h - 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLORS["inactive"], 1)

    g_color = COLORS["ok"] if gesture_confirmed else COLORS["white"]
    cv2.putText(frame, gesture_raw or "---", (10, h - 78),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, g_color, 2)

    # Hold progress bar
    bar_w = int(200 * hold_progress)
    cv2.rectangle(frame, (10, h - 60), (210, h - 48), COLORS["inactive"], 1)
    if bar_w > 0:
        cv2.rectangle(frame, (10, h - 60), (10 + bar_w, h - 48), COLORS["accent"], -1)

    cv2.putText(frame, "Hold to confirm", (10, h - 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, COLORS["inactive"], 1)

    # Legend (bottom right)
    legend = [
        ("1/2/3", "Select motor"),
        ("OK",    "Lock/toggle"),
        ("YOYO",  "Run all"),
        ("STOP",  "Stop all"),
        ("Q",     "Quit"),
    ]
    for j, (key, desc) in enumerate(legend):
        ly = h - 90 + j * 22
        cv2.putText(frame, f"{key}: {desc}", (w - 210, ly),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, COLORS["inactive"], 1)


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    # ── Load models ──
    gesture_model = load_gesture_model()
    face_recognizer, face_labels = load_face_model()
    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

    # ── Face authentication gate ──
    if face_recognizer is not None:
        if not face_auth_gate(face_recognizer, face_labels, face_cascade):
            print("[SYSTEM] Access denied. Exiting.")
            return
    else:
        print("[WARN] No face model — running without face auth.")
        print("       Run register_face.py to enable face security.\n")

    # ── Gesture control ──
    motors     = MotorDriver(count=3)
    debouncer  = GestureDebouncer()

    selected_motor   = 0
    gesture_raw      = None
    gesture_confirmed = False
    hold_progress    = 0.0

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    # Wait for camera to stabilise
    time.sleep(0.5)
    for _ in range(5):
        cap.read()

    print("\n[SYSTEM] Sign Motor Control — STARTED")
    print("  Show 1 / 2 / 3  → select motor")
    print("  OK sign          → toggle selected motor ON/OFF")
    print("  YoYo sign        → run ALL motors")
    print("  Press Q          → quit\n")

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6,
        model_complexity=0,
    ) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                print("[ERROR] Camera not accessible.")
                break

            frame = cv2.flip(frame, 1)
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            gesture_raw      = None
            gesture_confirmed = False

            if results.multi_hand_landmarks:
                hand_lms = results.multi_hand_landmarks[0]

                # Draw skeleton
                mp_drawing.draw_landmarks(
                    frame, hand_lms, mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style(),
                )

                lms = hand_lms.landmark

                # 1. Try rule-based first (for 1, 2, 3)
                gesture_raw = detect_rule_based(lms)

                # 2. If no rule match, try gesture model for OK and YOYO
                if gesture_raw is None and gesture_model is not None:
                    feats = extract_features(lms).reshape(1, -1)
                    proba = gesture_model.predict_proba(feats)[0]
                    if max(proba) >= CONFIDENCE_THRESH:
                        pred = gesture_model.predict(feats)[0]
                        if pred in ("YOYO", "OK", "STOP"):
                            gesture_raw = pred

                # 3. Debounce — only trigger after holding
                confirmed = debouncer.update(gesture_raw)

                # Hold progress for UI
                if gesture_raw and debouncer.start_time:
                    elapsed       = time.time() - debouncer.start_time
                    hold_progress = min(elapsed / GESTURE_HOLD_SEC, 1.0)
                else:
                    hold_progress = 0.0

                if confirmed:
                    gesture_confirmed = True
                    print(f"[GESTURE] Confirmed: {confirmed}")

                    if confirmed == "ONE":
                        selected_motor = 0
                        print("[ACTION] Motor 1 selected")

                    elif confirmed == "TWO":
                        selected_motor = 1
                        print("[ACTION] Motor 2 selected")

                    elif confirmed == "THREE":
                        selected_motor = 2
                        print("[ACTION] Motor 3 selected")

                    elif confirmed == "OK":
                        motors.toggle(selected_motor)
                        state = "ON" if motors.state[selected_motor] else "OFF"
                        print(f"[ACTION] Motor {selected_motor + 1} toggled → {state}")

                    elif confirmed == "YOYO":
                        motors.run_all()
                        print("[ACTION] ALL motors running!")

                    elif confirmed == "STOP":
                        motors.stop_all()
                        print("[ACTION] ALL motors STOPPED!")

            else:
                debouncer.update(None)
                hold_progress = 0.0

            # Draw UI overlay
            draw_overlay(
                frame,
                [{"on": motors.state[i], "angle": motors.angles[i]} for i in range(motors.count)],
                selected_motor,
                gesture_raw,
                gesture_confirmed,
                hold_progress,
            )

            cv2.imshow("Sign Motor Control", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    if IS_RASPBERRY_PI:
        motors.cleanup()
    print("[SYSTEM] Shutdown.")


if __name__ == "__main__":
    main()
