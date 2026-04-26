"""
Headless Gesture Recorder & Trainer (Web-based)
================================================
Use this on the Raspberry Pi (headless) — streams to your browser.

Usage:
  1. python record_gesture_web.py
  2. Open http://<PI_IP>:5001 in your browser
  3. Follow the on-screen instructions
  4. Press buttons on the web page to control recording
"""

import cv2
import mediapipe as mp
import numpy as np
import pickle
import time
import threading
import subprocess
import os

from flask import Flask, Response, render_template_string, jsonify, request
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

MODEL_PATH   = "gesture_model.pkl"
TARGET_EACH  = 150   # samples per class (reduced for Pi speed)

# ─── Camera Setup (same as web_app.py) ─────────────────────────────────────
USE_PICAMERA2 = False
USE_LIBCAMERA_SUB = False

try:
    from picamera2 import Picamera2
    USE_PICAMERA2 = True
except ImportError:
    pass

if not USE_PICAMERA2:
    try:
        import sys, glob
        sys_paths = glob.glob("/usr/lib/python3*/dist-packages")
        added = []
        for sp in sys_paths:
            if sp not in sys.path:
                sys.path.insert(0, sp)
                added.append(sp)
        from picamera2 import Picamera2
        USE_PICAMERA2 = True
    except ImportError:
        pass
    finally:
        for sp in added if 'added' in dir() else []:
            if sp in sys.path:
                sys.path.remove(sp)

if not USE_PICAMERA2:
    try:
        subprocess.run(["rpicam-vid", "--help"], capture_output=True, timeout=5)
        USE_LIBCAMERA_SUB = True
    except:
        try:
            subprocess.run(["libcamera-vid", "--help"], capture_output=True, timeout=5)
            USE_LIBCAMERA_SUB = True
        except:
            pass


class CamStream:
    def __init__(self, w=640, h=480):
        self.picam = None
        self.cap = None
        self.proc = None
        self._frame = None
        self._lock = threading.Lock()
        self._running = False

        if USE_PICAMERA2:
            self.picam = Picamera2()
            cfg = self.picam.create_preview_configuration(
                main={"size": (w, h), "format": "RGB888"})
            self.picam.configure(cfg)
            self.picam.start()
            time.sleep(1)
        elif USE_LIBCAMERA_SUB:
            for cmd in ["rpicam-vid", "libcamera-vid"]:
                try:
                    self.proc = subprocess.Popen(
                        [cmd, "-t", "0", "--width", str(w), "--height", str(h),
                         "--codec", "mjpeg", "--framerate", "15",
                         "-o", "-", "--nopreview"],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                        bufsize=w*h)
                    self._running = True
                    threading.Thread(target=self._mjpeg_loop, daemon=True).start()
                    for _ in range(50):
                        time.sleep(0.1)
                        with self._lock:
                            if self._frame is not None:
                                break
                    break
                except FileNotFoundError:
                    continue
        else:
            self.cap = cv2.VideoCapture(0)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            time.sleep(1)

    def _mjpeg_loop(self):
        buf = b""
        while self._running and self.proc.poll() is None:
            try:
                chunk = self.proc.stdout.read(8192)
                if not chunk: break
                buf += chunk
                while True:
                    s = buf.find(b"\xff\xd8")
                    if s == -1: buf = b""; break
                    e = buf.find(b"\xff\xd9", s+2)
                    if e == -1: buf = buf[s:]; break
                    jpg = buf[s:e+2]
                    buf = buf[e+2:]
                    fr = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                    if fr is not None:
                        with self._lock:
                            self._frame = fr
            except:
                break

    def read(self):
        if self.picam:
            try:
                rgb = self.picam.capture_array()
                return True, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            except:
                return False, None
        elif self.proc:
            with self._lock:
                if self._frame is not None:
                    return True, self._frame.copy()
            return False, None
        elif self.cap:
            return self.cap.read()
        return False, None

    def release(self):
        self._running = False
        if self.picam:
            try: self.picam.stop()
            except: pass
        elif self.proc:
            try: self.proc.terminate()
            except: pass
        elif self.cap:
            self.cap.release()


# ─── Feature Extraction ────────────────────────────────────────────────────
def extract_features(landmarks):
    wrist = landmarks[0]
    pts = []
    for lm in landmarks:
        pts.extend([lm.x - wrist.x, lm.y - wrist.y, lm.z - wrist.z])
    return np.array(pts, dtype=np.float32)


# ─── Flask App ──────────────────────────────────────────────────────────────
app = Flask(__name__)

# State
state = {
    "phase": "idle",       # idle, recording, training, done
    "gesture": "",         # current gesture being recorded
    "count": 0,            # samples collected
    "target": TARGET_EACH,
    "message": "Press a button to start recording a gesture",
    "gestures_done": [],
    "all_data": {},
    "recording": False,
}
output_frame = None
frame_lock = threading.Lock()

GESTURES = ["YOYO", "OK", "STOP", "OTHER"]

HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>Gesture Recorder</title>
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { background: #0a0e17; color: #e0e0e0; font-family: 'Segoe UI', sans-serif;
               display: flex; flex-direction: column; align-items: center; padding: 20px; }
        h1 { color: #00d4aa; margin-bottom: 15px; font-size: 1.5em; }
        .video-box { width: 640px; max-width: 95vw; border: 2px solid #1a2040;
                     border-radius: 12px; overflow: hidden; margin-bottom: 15px; }
        .video-box img { width: 100%; display: block; }
        .status { background: #111827; padding: 15px; border-radius: 10px;
                  width: 640px; max-width: 95vw; margin-bottom: 15px; text-align: center; }
        .status .msg { font-size: 1.1em; color: #fbbf24; margin-bottom: 8px; }
        .progress-bar { background: #1f2937; height: 30px; border-radius: 8px; overflow: hidden; }
        .progress-fill { height: 100%; background: linear-gradient(90deg, #059669, #10b981);
                         transition: width 0.3s; display: flex; align-items: center;
                         justify-content: center; color: white; font-weight: bold; }
        .buttons { display: flex; flex-wrap: wrap; gap: 10px; justify-content: center; margin-bottom: 15px; }
        .btn { padding: 12px 24px; border: none; border-radius: 8px; font-size: 1em;
               cursor: pointer; font-weight: bold; color: white; transition: 0.2s; }
        .btn:hover { transform: scale(1.05); }
        .btn-yoyo { background: #7c3aed; }
        .btn-ok { background: #2563eb; }
        .btn-stop { background: #dc2626; }
        .btn-other { background: #6b7280; }
        .btn-train { background: #059669; font-size: 1.2em; padding: 14px 40px; }
        .btn-toggle { background: #f59e0b; }
        .btn:disabled { opacity: 0.4; cursor: not-allowed; transform: none; }
        .done-list { color: #10b981; margin: 5px 0; }
        .info { color: #9ca3af; font-size: 0.85em; margin-top: 10px; }
    </style>
</head>
<body>
    <h1>🎯 Gesture Recorder</h1>

    <div class="video-box">
        <img src="/video_feed" alt="Camera">
    </div>

    <div class="status">
        <div class="msg" id="message">Loading...</div>
        <div class="progress-bar">
            <div class="progress-fill" id="progress" style="width: 0%">0/0</div>
        </div>
        <div class="done-list" id="done-list"></div>
    </div>

    <div class="buttons">
        <button class="btn btn-yoyo" onclick="startRecord('YOYO')" id="btn-yoyo">🤙 YOYO</button>
        <button class="btn btn-ok" onclick="startRecord('OK')" id="btn-ok">👌 OK</button>
        <button class="btn btn-stop" onclick="startRecord('STOP')" id="btn-stop">✋ STOP</button>
        <button class="btn btn-other" onclick="startRecord('OTHER')" id="btn-other">🤚 OTHER</button>
    </div>
    <div class="buttons">
        <button class="btn btn-toggle" onclick="toggleRec()" id="btn-rec">⏺ START RECORDING</button>
    </div>
    <div class="buttons">
        <button class="btn btn-train" onclick="train()" id="btn-train" disabled>🚀 TRAIN MODEL</button>
    </div>
    <div class="info">Record each gesture ~150 samples. Press gesture button, then START RECORDING, show your gesture to camera.</div>

    <script>
        function startRecord(g) {
            fetch('/api/select_gesture?g=' + g).then(r => r.json()).then(d => updateUI(d));
        }
        function toggleRec() {
            fetch('/api/toggle_recording').then(r => r.json()).then(d => updateUI(d));
        }
        function train() {
            document.getElementById('btn-train').disabled = true;
            document.getElementById('message').textContent = 'Training model... please wait';
            fetch('/api/train').then(r => r.json()).then(d => updateUI(d));
        }
        function updateUI(d) {
            document.getElementById('message').textContent = d.message || '';
            let pct = d.target > 0 ? (d.count / d.target * 100) : 0;
            let bar = document.getElementById('progress');
            bar.style.width = pct + '%';
            bar.textContent = d.count + '/' + d.target;
            document.getElementById('done-list').textContent = 'Done: ' + (d.gestures_done || []).join(', ');
            document.getElementById('btn-rec').textContent = d.recording ? '⏸ PAUSE' : '⏺ START RECORDING';
            document.getElementById('btn-train').disabled = (d.gestures_done || []).length < 3;
        }
        setInterval(() => {
            fetch('/api/status').then(r => r.json()).then(d => updateUI(d));
        }, 500);
    </script>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(HTML_PAGE)

@app.route("/api/status")
def api_status():
    return jsonify(state)

@app.route("/api/select_gesture")
def select_gesture():
    g = request.args.get("g", "")
    if g in GESTURES:
        state["gesture"] = g
        state["recording"] = False
        state["count"] = len(state["all_data"].get(g, []))
        state["message"] = f"Selected: {g} — press START RECORDING and show gesture"
    return jsonify(state)

@app.route("/api/toggle_recording")
def toggle_recording():
    if not state["gesture"]:
        state["message"] = "Select a gesture first!"
        return jsonify(state)
    state["recording"] = not state["recording"]
    if state["recording"]:
        state["message"] = f"RECORDING {state['gesture']} — show your gesture now!"
    else:
        state["message"] = f"Paused {state['gesture']} at {state['count']} samples"
    return jsonify(state)

@app.route("/api/train")
def api_train():
    state["recording"] = False
    state["message"] = "Training model..."
    state["phase"] = "training"

    try:
        X_all, y_all = [], []
        for label, samples in state["all_data"].items():
            X_all.extend(samples)
            y_all.extend([label] * len(samples))

        X = np.array(X_all)
        y = np.array(y_all)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y)

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("svm", SVC(kernel="rbf", probability=True, C=10, gamma="scale")),
        ])
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        report = classification_report(y_test, y_pred)
        print("\n" + report)

        from sklearn.metrics import accuracy_score
        acc = accuracy_score(y_test, y_pred)

        with open(MODEL_PATH, "wb") as f:
            pickle.dump(model, f)

        state["message"] = f"✅ Model trained! Accuracy: {acc:.0%} — Saved to {MODEL_PATH}"
        state["phase"] = "done"
        print(f"[SAVE] Model saved to {MODEL_PATH} — accuracy: {acc:.0%}")
    except Exception as e:
        state["message"] = f"❌ Training failed: {e}"
        state["phase"] = "idle"

    return jsonify(state)

@app.route("/video_feed")
def video_feed():
    def gen():
        while True:
            with frame_lock:
                f = output_frame
            if f is None:
                time.sleep(0.05)
                continue
            _, buf = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 70])
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")
            time.sleep(0.05)
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


# ─── Background Camera + Recording Loop ─────────────────────────────────────
def camera_loop():
    global output_frame
    cam = CamStream(640, 480)

    with mp_hands.Hands(
        static_image_mode=False, max_num_hands=1,
        min_detection_confidence=0.7, min_tracking_confidence=0.6,
        model_complexity=0,
    ) as hands:

        while True:
            ret, frame = cam.read()
            if not ret:
                time.sleep(0.1)
                continue

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            hand_detected = False
            if result.multi_hand_landmarks:
                hand_detected = True
                hlm = result.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(frame, hlm, mp_hands.HAND_CONNECTIONS)

                if state["recording"] and state["gesture"]:
                    feats = extract_features(hlm.landmark)
                    g = state["gesture"]
                    if g not in state["all_data"]:
                        state["all_data"][g] = []
                    state["all_data"][g].append(feats)
                    state["count"] = len(state["all_data"][g])

                    if state["count"] >= TARGET_EACH:
                        state["recording"] = False
                        if g not in state["gestures_done"]:
                            state["gestures_done"].append(g)
                        state["message"] = f"✅ {g} done! ({state['count']} samples)"

            # Draw HUD
            h, w = frame.shape[:2]
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, 60), (10, 10, 15), -1)
            cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)

            g_text = state["gesture"] or "---"
            color = (0, 220, 100) if state["recording"] else (0, 180, 255)
            cv2.putText(frame, f"{g_text}: {state['count']}/{TARGET_EACH}", (15, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            rec_text = "🔴 REC" if state["recording"] else "⏸ PAUSED"
            cv2.putText(frame, rec_text, (15, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            if hand_detected:
                cv2.putText(frame, "HAND OK", (w - 120, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 100), 2)
            else:
                cv2.putText(frame, "NO HAND", (w - 130, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 200), 2)

            # Progress bar on frame
            pct = state["count"] / TARGET_EACH if TARGET_EACH > 0 else 0
            bar_w = int((w - 40) * min(pct, 1.0))
            cv2.rectangle(frame, (20, h - 20), (w - 20, h - 8), (40, 40, 40), -1)
            cv2.rectangle(frame, (20, h - 20), (20 + bar_w, h - 8), (0, 200, 100), -1)

            with frame_lock:
                output_frame = frame.copy()

            time.sleep(0.03)


if __name__ == "__main__":
    print("=" * 50)
    print("  Gesture Recorder (Web-based)")
    print("  Open: http://0.0.0.0:5001")
    print("=" * 50)

    threading.Thread(target=camera_loop, daemon=True).start()
    app.run(host="0.0.0.0", port=5001, threaded=True, debug=False)
