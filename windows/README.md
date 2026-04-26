# 🖥️ Windows (Desktop) Setup

This folder contains the **desktop version** of the gesture-controlled motor system.
Use this for **development, testing, and training** on your Windows PC.

## Files

| File | Purpose |
|------|---------|
| `main_1.py` | Main app with `cv2.imshow` window (needs monitor) |
| `motor_sim.py` | Simulated motors (prints to console, no GPIO) |
| `record_gesture_1.py` | Train gesture model using webcam |
| `register_face.py` | Enroll your face using webcam |
| `gesture_model.pkl` | Trained gesture SVM model |
| `face_model.yml` | Trained LBPH face model |
| `face_labels.pkl` | Face label mapping |
| `yoyo_model.pkl` | Legacy YoYo-only model |
| `requirements.txt` | Python dependencies |

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Register your face (one-time)
python register_face.py

# 3. Train gestures (one-time)
python record_gesture_1.py

# 4. Run the app
python main_1.py
```

## Notes
- Uses your **laptop webcam** (not Pi camera)
- Motors are **simulated** — displayed in console
- Good for testing gesture recognition before deploying to Pi
