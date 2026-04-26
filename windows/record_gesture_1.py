"""
Gesture Recorder & Trainer (Multi-Class)
==========================================
Run this BEFORE main.py to teach the system your gestures.

Steps:
  1. python record_gesture_1.py
  2. Follow on-screen instructions
  3. Perform your YoYo sign ~200 times when prompted
  4. Perform your OK sign ~200 times when prompted
  5. Then perform random/other gestures ~200 times (negative samples)
  6. Model saves as gesture_model.pkl — then run main.py
"""

import cv2
import mediapipe as mp
import numpy as np
import pickle
import time
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

MODEL_PATH   = "gesture_model.pkl"
TARGET_EACH  = 200   # samples per class


def extract_features(landmarks):
    wrist = landmarks[0]
    pts   = []
    for lm in landmarks:
        pts.append(lm.x - wrist.x)
        pts.append(lm.y - wrist.y)
        pts.append(lm.z - wrist.z)
    return np.array(pts, dtype=np.float32)


def collect_samples(label, target_count):
    """Open camera and collect landmark samples for a given label."""
    cap  = cv2.VideoCapture(0)
    data = []

    print(f"\n[RECORD] Collecting '{label}' samples — target: {target_count}")
    print("  Press SPACE to start recording, Q to stop early.\n")

    recording = False

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6,
        model_complexity=0,
    ) as hands:

        while len(data) < target_count:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            if results.multi_hand_landmarks:
                hand_lms = results.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)

                if recording:
                    feats = extract_features(hand_lms.landmark)
                    data.append(feats)

            # HUD
            collected = len(data)
            progress  = collected / target_count
            bar_w     = int(400 * progress)

            color = (0, 220, 100) if recording else (0, 180, 255)

            cv2.rectangle(frame, (20, 20), (420, 50), (40, 40, 40), -1)
            cv2.rectangle(frame, (20, 20), (20 + bar_w, 50), color, -1)
            cv2.putText(frame, f"{label} — {collected}/{target_count}",
                        (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            state_text = "RECORDING" if recording else "Press SPACE to start"
            cv2.putText(frame, state_text, (20, 115),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 220, 100) if recording else (255, 255, 255), 1)

            cv2.putText(frame, "Q = stop early", (20, frame.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 120, 120), 1)

            cv2.imshow("Gesture Recorder", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord(" "):
                recording = not recording
                if recording:
                    print(f"  [REC] Recording started...")
                else:
                    print(f"  [PAUSE] Paused at {len(data)} samples")

            elif key == ord("q"):
                print(f"  [STOP] Stopped early at {len(data)} samples")
                break

    cap.release()
    cv2.destroyAllWindows()
    print(f"  [DONE] Collected {len(data)} samples for '{label}'")
    return data


def train_model(gesture_data):
    """
    Train multi-class SVM from a dict of {label: [samples]}.
    """
    X_all = []
    y_all = []
    for label, samples in gesture_data.items():
        X_all.extend(samples)
        y_all.extend([label] * len(samples))

    X = np.array(X_all)
    y = np.array(y_all)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm",    SVC(kernel="rbf", probability=True, C=10, gamma="scale")),
    ])

    print("\n[TRAIN] Training multi-class SVM classifier...")
    model.fit(X_train, y_train)

    print("\n[EVAL] Test set results:")
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred))

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    print(f"[SAVE] Model saved to {MODEL_PATH}")
    return model


def main():
    print("=" * 50)
    print("  Gesture Trainer (YoYo + OK + STOP)")
    print("=" * 50)

    gesture_data = {}

    # ── Step 1: YoYo gesture ──
    print()
    print("Step 1: Perform your YOYO sign repeatedly.")
    print("        (Hold it, move naturally, vary angle slightly)")
    input("  Press ENTER when ready for Step 1...")

    yoyo_samples = collect_samples("YOYO", TARGET_EACH)
    if len(yoyo_samples) < 50:
        print("[ERROR] Too few YOYO samples. Need at least 50. Exiting.")
        return
    gesture_data["YOYO"] = yoyo_samples

    # ── Step 2: OK gesture ──
    print()
    print("Step 2: Perform your OK sign repeatedly.")
    print("        (Thumb + index touching in a circle, other fingers up)")
    input("  Press ENTER when ready for Step 2...")

    ok_samples = collect_samples("OK", TARGET_EACH)
    if len(ok_samples) < 50:
        print("[ERROR] Too few OK samples. Need at least 50. Exiting.")
        return
    gesture_data["OK"] = ok_samples

    # ── Step 3: STOP gesture ──
    print()
    print("Step 3: Perform your STOP/disable sign repeatedly.")
    print("        (The sign you want to use to STOP all motors)")
    input("  Press ENTER when ready for Step 3...")

    stop_samples = collect_samples("STOP", TARGET_EACH)
    if len(stop_samples) < 50:
        print("[ERROR] Too few STOP samples. Need at least 50. Exiting.")
        return
    gesture_data["STOP"] = stop_samples

    # ── Step 4: Random / Other gestures ──
    print()
    print("Step 4: Perform RANDOM other gestures (not YoYo, OK, or STOP).")
    print("        (Idle hands, pointing, fist, anything else)")
    input("  Press ENTER when ready for Step 4...")

    other_samples = collect_samples("OTHER", TARGET_EACH)
    if len(other_samples) < 50:
        print("[ERROR] Too few OTHER samples. Need at least 50. Exiting.")
        return
    gesture_data["OTHER"] = other_samples

    # ── Train ──
    train_model(gesture_data)

    print()
    print("[DONE] Training complete! Now run: python main_1.py")


if __name__ == "__main__":
    main()
