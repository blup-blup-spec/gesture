"""
Headless Face Registration (Web-based)
=======================================
Use this on the Raspberry Pi (headless) — streams to your browser.

Usage:
  1. python register_face_web.py
  2. Open http://<PI_IP>:5002 in your browser
  3. Press CAPTURE to take 20 photos of your face
  4. Press TRAIN to build the face model
"""

import cv2
import numpy as np
import pickle
import time
import threading
import subprocess
import os

from flask import Flask, Response, render_template_string, jsonify, request

FACE_MODEL  = "face_model.yml"
FACE_LABELS = "face_labels.pkl"
CASCADE     = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(CASCADE)

# ─── Camera (same as web_app.py) ───────────────────────────────────────────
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
            cfg = self.picam.create_preview_configuration(main={"size": (w, h), "format": "RGB888"})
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
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=w*h)
                    self._running = True
                    threading.Thread(target=self._mjpeg_loop, daemon=True).start()
                    for _ in range(50):
                        time.sleep(0.1)
                        with self._lock:
                            if self._frame is not None: break
                    break
                except FileNotFoundError:
                    continue
        else:
            self.cap = cv2.VideoCapture(0)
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
                        with self._lock: self._frame = fr
            except: break

    def read(self):
        if self.picam:
            try:
                return True, cv2.cvtColor(self.picam.capture_array(), cv2.COLOR_RGB2BGR)
            except: return False, None
        elif self.proc:
            with self._lock:
                if self._frame is not None: return True, self._frame.copy()
            return False, None
        elif self.cap: return self.cap.read()
        return False, None

    def release(self):
        self._running = False
        if self.picam:
            try: self.picam.stop()
            except: pass
        elif self.proc:
            try: self.proc.terminate()
            except: pass
        elif self.cap: self.cap.release()


# ─── Flask ──────────────────────────────────────────────────────────────────
app = Flask(__name__)

state = {
    "phase": "idle",
    "captured": 0,
    "target": 20,
    "message": "Position your face in the frame, then press CAPTURE",
    "capturing": False,
}
face_images = []
output_frame = None
frame_lock = threading.Lock()

HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Face Registration</title>
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { background: #0a0e17; color: #e0e0e0; font-family: 'Segoe UI', sans-serif;
               display: flex; flex-direction: column; align-items: center; padding: 20px; }
        h1 { color: #00d4aa; margin-bottom: 15px; }
        .video-box { width: 640px; max-width: 95vw; border: 2px solid #1a2040;
                     border-radius: 12px; overflow: hidden; margin-bottom: 15px; }
        .video-box img { width: 100%; display: block; }
        .status { background: #111827; padding: 15px; border-radius: 10px;
                  width: 640px; max-width: 95vw; margin-bottom: 15px; text-align: center; }
        .msg { font-size: 1.1em; color: #fbbf24; margin-bottom: 10px; }
        .progress-bar { background: #1f2937; height: 25px; border-radius: 8px; overflow: hidden; }
        .progress-fill { height: 100%; background: linear-gradient(90deg, #2563eb, #60a5fa);
                         transition: width 0.3s; display: flex; align-items: center;
                         justify-content: center; color: white; font-weight: bold; }
        .buttons { display: flex; gap: 15px; }
        .btn { padding: 14px 30px; border: none; border-radius: 10px; font-size: 1.1em;
               cursor: pointer; font-weight: bold; color: white; transition: 0.2s; }
        .btn:hover { transform: scale(1.05); }
        .btn-cap { background: #2563eb; }
        .btn-train { background: #059669; }
        .btn:disabled { opacity: 0.4; cursor: not-allowed; }
    </style>
</head>
<body>
    <h1>👤 Face Registration</h1>
    <div class="video-box"><img src="/video_feed" alt="Camera"></div>
    <div class="status">
        <div class="msg" id="msg">Loading...</div>
        <div class="progress-bar">
            <div class="progress-fill" id="bar" style="width:0%">0/20</div>
        </div>
    </div>
    <div class="buttons">
        <button class="btn btn-cap" onclick="capture()" id="btn-cap">📸 CAPTURE (20 photos)</button>
        <button class="btn btn-train" onclick="train()" id="btn-train" disabled>🧠 TRAIN MODEL</button>
    </div>
    <script>
        function capture() {
            fetch('/api/capture').then(r=>r.json()).then(d=>update(d));
        }
        function train() {
            document.getElementById('btn-train').disabled = true;
            document.getElementById('msg').textContent = 'Training...';
            fetch('/api/train').then(r=>r.json()).then(d=>update(d));
        }
        function update(d) {
            document.getElementById('msg').textContent = d.message;
            let pct = d.target > 0 ? d.captured/d.target*100 : 0;
            let b = document.getElementById('bar');
            b.style.width = pct+'%';
            b.textContent = d.captured+'/'+d.target;
            document.getElementById('btn-train').disabled = d.captured < 15;
        }
        setInterval(()=>fetch('/api/status').then(r=>r.json()).then(d=>update(d)), 500);
    </script>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(HTML)

@app.route("/api/status")
def api_status():
    return jsonify(state)

@app.route("/api/capture")
def api_capture():
    state["capturing"] = True
    state["message"] = "Capturing... look at the camera and move slightly"
    return jsonify(state)

@app.route("/api/train")
def api_train():
    state["capturing"] = False
    if len(face_images) < 15:
        state["message"] = "Need at least 15 face photos!"
        return jsonify(state)

    state["message"] = "Training face model..."
    try:
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        labels = {0: "owner"}
        recognizer.train(face_images, np.array([0] * len(face_images)))
        recognizer.write(FACE_MODEL)
        with open(FACE_LABELS, "wb") as f:
            pickle.dump(labels, f)
        state["message"] = f"✅ Face model saved! ({len(face_images)} photos) — Now run web_app.py"
        state["phase"] = "done"
        print(f"[SAVE] Face model saved — {len(face_images)} training images")
    except Exception as e:
        state["message"] = f"❌ Error: {e}"
    return jsonify(state)

@app.route("/video_feed")
def video_feed():
    def gen():
        while True:
            with frame_lock:
                f = output_frame
            if f is None: time.sleep(0.05); continue
            _, buf = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 70])
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
            time.sleep(0.05)
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


def camera_loop():
    global output_frame
    cam = CamStream(640, 480)
    capture_interval = 0.3  # seconds between auto-captures

    while True:
        ret, frame = cam.read()
        if not ret:
            time.sleep(0.1)
            continue

        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(gray, 1.3, 5, minSize=(100, 100))

        for (x, y, fw, fh) in faces:
            if state["capturing"] and state["captured"] < state["target"]:
                face_roi = cv2.resize(gray[y:y+fh, x:x+fw], (200, 200))
                face_images.append(face_roi)
                state["captured"] = len(face_images)
                cv2.rectangle(frame, (x, y), (x+fw, y+fh), (50, 220, 100), 3)
                cv2.putText(frame, f"CAPTURED {state['captured']}", (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (50, 220, 100), 2)

                if state["captured"] >= state["target"]:
                    state["capturing"] = False
                    state["message"] = f"✅ {state['captured']} photos taken! Press TRAIN MODEL"
                else:
                    state["message"] = f"Capturing... {state['captured']}/{state['target']}"
                time.sleep(capture_interval)
            else:
                cv2.rectangle(frame, (x, y), (x+fw, y+fh), (0, 180, 255), 2)
                cv2.putText(frame, "FACE DETECTED", (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 180, 255), 2)
            break

        # HUD
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 40), (10, 10, 15), -1)
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
        cv2.putText(frame, f"Faces: {state['captured']}/{state['target']}",
                    (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 220), 2)

        with frame_lock:
            output_frame = frame.copy()

        time.sleep(0.03)


if __name__ == "__main__":
    print("=" * 50)
    print("  Face Registration (Web-based)")
    print("  Open: http://0.0.0.0:5002")
    print("=" * 50)

    threading.Thread(target=camera_loop, daemon=True).start()
    app.run(host="0.0.0.0", port=5002, threaded=True, debug=False)
