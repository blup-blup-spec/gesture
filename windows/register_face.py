"""
Face Registration & Trainer
=============================
Run this ONCE to register your face for the security gate.

Steps:
  1. python register_face.py
  2. Press SPACE to start capturing face images
  3. Move your head slightly (angle, tilt) — captures ~30 images
  4. Model saves as face_model.yml + face_labels.pkl
  5. Then run main.py — only your face will unlock gesture control
"""

import cv2
import numpy as np
import pickle
import os

MODEL_PATH  = "face_model.yml"
LABELS_PATH = "face_labels.pkl"
TARGET_IMGS = 30
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


def main():
    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

    print("=" * 50)
    print("  Face Registration")
    print("=" * 50)
    print()
    print("  This will capture your face for authentication.")
    print("  Move your head slightly between captures")
    print("  (different angles, tilt, distance).")
    print()
    input("  Press ENTER when ready...")

    cap = cv2.VideoCapture(0)
    faces_captured = []
    labels = []
    user_label = 1  # Label for the authorized user
    capturing = False

    print(f"\n[REGISTER] Target: {TARGET_IMGS} face images")
    print("  Press SPACE to start/pause capturing")
    print("  Press Q to stop early\n")

    while len(faces_captured) < TARGET_IMGS:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Camera not accessible.")
            break

        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces
        detected = face_cascade.detectMultiScale(
            gray, scaleFactor=1.3, minNeighbors=5, minSize=(100, 100)
        )

        for (x, y, w, h) in detected:
            # Draw rectangle around face
            color = (0, 220, 100) if capturing else (0, 180, 255)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

            if capturing:
                face_roi = gray[y:y+h, x:x+w]
                face_roi = cv2.resize(face_roi, (200, 200))
                faces_captured.append(face_roi)
                labels.append(user_label)

        # HUD
        count = len(faces_captured)
        progress = count / TARGET_IMGS
        bar_w = int(400 * progress)

        color = (0, 220, 100) if capturing else (0, 180, 255)
        cv2.rectangle(frame, (20, 20), (420, 50), (40, 40, 40), -1)
        cv2.rectangle(frame, (20, 20), (20 + bar_w, 50), color, -1)
        cv2.putText(frame, f"FACE — {count}/{TARGET_IMGS}",
                    (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        state_text = "CAPTURING" if capturing else "Press SPACE to start"
        cv2.putText(frame, state_text, (20, 115),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 220, 100) if capturing else (255, 255, 255), 1)

        if len(detected) == 0:
            cv2.putText(frame, "No face detected — look at camera",
                        (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (50, 50, 220), 1)

        cv2.putText(frame, "Q = stop early", (20, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 120, 120), 1)

        cv2.imshow("Face Registration", frame)
        key = cv2.waitKey(100) & 0xFF  # Slower capture rate for variety

        if key == ord(" "):
            capturing = not capturing
            if capturing:
                print("  [REC] Capturing started...")
            else:
                print(f"  [PAUSE] Paused at {len(faces_captured)} images")

        elif key == ord("q"):
            print(f"  [STOP] Stopped early at {len(faces_captured)} images")
            break

    cap.release()
    cv2.destroyAllWindows()

    if len(faces_captured) < 5:
        print("[ERROR] Too few face images. Need at least 5. Exiting.")
        return

    print(f"  [DONE] Captured {len(faces_captured)} face images")
    print("\n[TRAIN] Training LBPH face recognizer...")

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces_captured, np.array(labels))
    recognizer.write(MODEL_PATH)

    # Save label mapping
    label_map = {user_label: "AUTHORIZED_USER"}
    with open(LABELS_PATH, "wb") as f:
        pickle.dump(label_map, f)

    print(f"[SAVE] Face model saved to {MODEL_PATH}")
    print(f"[SAVE] Labels saved to {LABELS_PATH}")
    print("\n[DONE] Face registration complete! Now run: python main_1.py")


if __name__ == "__main__":
    main()
