"""
Flask Web Interface for Headless Gesture Control
==================================================
Streams the camera feed + gesture/motor status to any browser.
Access at: http://<PI_IP>:5000

Replaces cv2.imshow for headless Raspberry Pi operation.
"""

from flask import Flask, Response, render_template_string, jsonify
import cv2
import mediapipe as mp
import numpy as np
import pickle
import time
import os
import threading

# ─── PiCamera2 AUTO-DETECT ────────────────────────────────────────────────────
import subprocess
import sys

USE_PICAMERA2 = False
USE_LIBCAMERA_SUB = False  # subprocess fallback
Picamera2 = None

# Try 1: Direct import
try:
    from picamera2 import Picamera2
    USE_PICAMERA2 = True
    print("[INFO] PiCamera2 imported directly")
except ImportError:
    pass

# Try 2: Import from system Python's site-packages (for conda envs)
if not USE_PICAMERA2:
    try:
        import glob
        sys_paths = glob.glob("/usr/lib/python3*/dist-packages")
        added_paths = []
        for sp in sys_paths:
            if sp not in sys.path:
                sys.path.insert(0, sp)
                added_paths.append(sp)
        from picamera2 import Picamera2
        USE_PICAMERA2 = True
        print(f"[INFO] PiCamera2 imported from system site-packages")
    except ImportError:
        pass
    finally:
        # REMOVE system paths so they don't override conda packages
        # (e.g. system RPi.GPIO uses lgpio which is Python 3.13 only)
        for sp in added_paths:
            if sp in sys.path:
                sys.path.remove(sp)

# Try 3: Check if rpicam-vid is available (subprocess fallback)
if not USE_PICAMERA2:
    try:
        result = subprocess.run(["rpicam-vid", "--help"], capture_output=True, timeout=5)
        USE_LIBCAMERA_SUB = True
        print("[INFO] rpicam-vid found — using subprocess camera capture")
    except (FileNotFoundError, subprocess.TimeoutExpired):
        try:
            result = subprocess.run(["libcamera-vid", "--help"], capture_output=True, timeout=5)
            USE_LIBCAMERA_SUB = True
            print("[INFO] libcamera-vid found — using subprocess camera capture")
        except (FileNotFoundError, subprocess.TimeoutExpired):
            print("[INFO] No PiCamera2 or libcamera tools — using OpenCV (USB/webcam)")


class CameraStream:
    """Wrapper: PiCamera2 → rpicam-vid subprocess → OpenCV fallback."""

    def __init__(self, width=640, height=480):
        self.width = width
        self.height = height
        self.picam = None
        self.cap = None
        self.proc = None
        self._latest_frame = None
        self._frame_lock = threading.Lock()
        self._running = False

        if USE_PICAMERA2:
            try:
                self.picam = Picamera2()
                config = self.picam.create_preview_configuration(
                    main={"size": (width, height), "format": "RGB888"}
                )
                self.picam.configure(config)
                self.picam.start()
                time.sleep(1)
                print(f"[CAM] PiCamera2 started @ {width}x{height}")
            except Exception as e:
                print(f"[CAM] PiCamera2 init failed: {e}, trying subprocess...")
                self.picam = None
                self._start_subprocess(width, height)

        elif USE_LIBCAMERA_SUB:
            self._start_subprocess(width, height)

        else:
            self.cap = cv2.VideoCapture(0)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            time.sleep(1)
            print(f"[CAM] OpenCV camera started @ {width}x{height}")

    def _start_subprocess(self, width, height):
        """Start rpicam-vid piping MJPEG to stdout + background reader thread."""
        for cmd_name in ["rpicam-vid", "libcamera-vid"]:
            try:
                cmd = [
                    cmd_name, "-t", "0",
                    "--width", str(width), "--height", str(height),
                    "--codec", "mjpeg", "--framerate", "15",
                    "-o", "-", "--nopreview",
                ]
                self.proc = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    bufsize=width * height
                )
                self._running = True
                reader = threading.Thread(target=self._read_mjpeg_loop, daemon=True)
                reader.start()
                # Wait for first frame
                for _ in range(50):  # up to 5 seconds
                    time.sleep(0.1)
                    with self._frame_lock:
                        if self._latest_frame is not None:
                            break
                print(f"[CAM] {cmd_name} started @ {width}x{height} (MJPEG threaded)")
                return
            except FileNotFoundError:
                continue
        print("[CAM ERROR] No camera tool available!")

    def _read_mjpeg_loop(self):
        """Background thread: continuously reads MJPEG from pipe."""
        buf = b""
        while self._running and self.proc and self.proc.poll() is None:
            try:
                chunk = self.proc.stdout.read(8192)
                if not chunk:
                    break
                buf += chunk
                # Find JPEG boundaries
                while True:
                    start = buf.find(b"\xff\xd8")
                    if start == -1:
                        buf = b""
                        break
                    end = buf.find(b"\xff\xd9", start + 2)
                    if end == -1:
                        buf = buf[start:]  # keep from start marker
                        break
                    # Complete JPEG found
                    jpg_data = buf[start:end + 2]
                    buf = buf[end + 2:]
                    frame = cv2.imdecode(
                        np.frombuffer(jpg_data, dtype=np.uint8),
                        cv2.IMREAD_COLOR
                    )
                    if frame is not None:
                        with self._frame_lock:
                            self._latest_frame = frame
            except Exception as e:
                print(f"[CAM THREAD ERROR] {e}")
                break
        print("[CAM] Reader thread exited")

    def read(self):
        """Returns (success, frame_bgr) — never blocks."""
        if self.picam:
            try:
                frame_rgb = self.picam.capture_array()
                frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                return True, frame_bgr
            except Exception as e:
                print(f"[CAM ERROR] {e}")
                return False, None

        elif self.proc:
            with self._frame_lock:
                if self._latest_frame is not None:
                    return True, self._latest_frame.copy()
            return False, None

        elif self.cap:
            return self.cap.read()

        return False, None

    def release(self):
        self._running = False
        if self.picam:
            try:
                self.picam.stop()
            except:
                pass
            print("[CAM] PiCamera2 stopped")
        elif self.proc:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=3)
            except:
                pass
            print("[CAM] Subprocess camera stopped")
        elif self.cap:
            self.cap.release()
            print("[CAM] OpenCV camera released")

# Auto-detect Raspberry Pi vs Desktop
IS_RASPBERRY_PI = os.path.exists("/proc/device-tree/model")
if IS_RASPBERRY_PI:
    from motor_gpio import MotorController as MotorDriver
else:
    from motor_sim import MotorSimulator as MotorDriver

# ─── CONFIG ───────────────────────────────────────────────────────────────────
FRAME_WIDTH       = 640
FRAME_HEIGHT      = 480
MODEL_PATH        = "gesture_model.pkl"
FACE_MODEL        = "face_model.yml"
FACE_LABELS       = "face_labels.pkl"
CONFIDENCE_THRESH = 0.45   # lowered further for Pi camera
FACE_CONFIDENCE   = 160    # raised for Pi camera (lower = stricter)
GESTURE_HOLD_SEC  = 0.5    # faster response
GESTURE_COOLDOWN  = 0.8    # cooldown between actions
LABEL_PERSIST_SEC = 1.0    # how long gesture label stays visible
CASCADE_PATH      = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

# ─── FLASK APP ────────────────────────────────────────────────────────────────
app = Flask(__name__)

# Global state
system_state = {
    "authenticated": False,
    "selected_motor": 0,
    "motors": [False, False, False],
    "current_gesture": "NONE",
    "status": "Starting...",
    "face_status": "WAITING",
}

output_frame = None
frame_lock = threading.Lock()


# ─── HTML TEMPLATE ────────────────────────────────────────────────────────────
HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Gesture Motor Control</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', Tahoma, sans-serif;
            background: #0a0a0f;
            color: #e0e0e0;
            min-height: 100vh;
        }
        .container {
            max-width: 900px;
            margin: 0 auto;
            padding: 20px;
        }
        h1 {
            text-align: center;
            color: #00dca0;
            font-size: 1.8rem;
            margin-bottom: 20px;
            text-shadow: 0 0 20px rgba(0, 220, 160, 0.3);
        }
        .video-container {
            position: relative;
            border-radius: 12px;
            overflow: hidden;
            border: 2px solid #1a1a2e;
            margin-bottom: 20px;
            box-shadow: 0 4px 30px rgba(0, 0, 0, 0.5);
        }
        .video-container img {
            width: 100%;
            display: block;
        }
        .status-bar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            background: #12121a;
            border-radius: 10px;
            padding: 15px 20px;
            margin-bottom: 15px;
            border: 1px solid #1e1e2e;
        }
        .status-item {
            text-align: center;
        }
        .status-label {
            font-size: 0.75rem;
            color: #666;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        .status-value {
            font-size: 1.2rem;
            font-weight: 700;
            margin-top: 4px;
        }
        .motors-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 12px;
            margin-bottom: 15px;
        }
        .motor-card {
            background: #12121a;
            border-radius: 10px;
            padding: 20px;
            text-align: center;
            border: 2px solid #1e1e2e;
            transition: all 0.3s ease;
        }
        .motor-card.active {
            border-color: #00dca0;
            box-shadow: 0 0 20px rgba(0, 220, 160, 0.15);
        }
        .motor-card.selected {
            border-color: #ffd700;
            background: #1a1a10;
        }
        .motor-card h3 {
            font-size: 1rem;
            margin-bottom: 8px;
        }
        .motor-status {
            font-size: 1.5rem;
            font-weight: 700;
        }
        .motor-status.on { color: #00dca0; }
        .motor-status.off { color: #444; }
        .gesture-display {
            background: #12121a;
            border-radius: 10px;
            padding: 15px 20px;
            text-align: center;
            border: 1px solid #1e1e2e;
            margin-bottom: 15px;
        }
        .gesture-name {
            font-size: 2rem;
            font-weight: 700;
            color: #00b4d8;
        }
        .auth-badge {
            display: inline-block;
            padding: 4px 12px;
            border-radius: 20px;
            font-size: 0.85rem;
            font-weight: 600;
        }
        .auth-badge.granted { background: #0a3020; color: #00dca0; }
        .auth-badge.denied  { background: #301010; color: #ff4444; }
        .auth-badge.waiting { background: #302000; color: #ffa500; }
        .legend {
            background: #12121a;
            border-radius: 10px;
            padding: 15px 20px;
            border: 1px solid #1e1e2e;
        }
        .legend h3 { color: #00dca0; margin-bottom: 10px; font-size: 0.9rem; }
        .legend-item {
            display: flex;
            justify-content: space-between;
            padding: 4px 0;
            font-size: 0.85rem;
        }
        .legend-key { color: #00b4d8; font-weight: 600; }
    </style>
</head>
<body>
    <div class="container">
        <h1>🤖 Gesture Motor Control</h1>

        <div class="video-container">
            <img src="/video_feed" alt="Camera Feed">
        </div>

        <div class="status-bar">
            <div class="status-item">
                <div class="status-label">Auth</div>
                <div id="auth-status" class="auth-badge waiting">WAITING</div>
            </div>
            <div class="status-item">
                <div class="status-label">Selected Motor</div>
                <div id="selected-motor" class="status-value" style="color: #ffd700;">1</div>
            </div>
            <div class="status-item">
                <div class="status-label">Gesture</div>
                <div id="current-gesture" class="status-value" style="color: #00b4d8;">—</div>
            </div>
        </div>

        <div class="motors-grid">
            <div class="motor-card selected" id="motor-0">
                <h3>Motor 1</h3>
                <div class="motor-status off" id="motor-status-0">OFF</div>
                <div class="status-label">GPIO 17</div>
            </div>
            <div class="motor-card" id="motor-1">
                <h3>Motor 2</h3>
                <div class="motor-status off" id="motor-status-1">OFF</div>
                <div class="status-label">GPIO 27</div>
            </div>
            <div class="motor-card" id="motor-2">
                <h3>Motor 3</h3>
                <div class="motor-status off" id="motor-status-2">OFF</div>
                <div class="status-label">GPIO 22</div>
            </div>
        </div>

        <div class="legend">
            <h3>GESTURE CONTROLS</h3>
            <div class="legend-item"><span class="legend-key">☝️ Show 1/2/3</span><span>Select motor</span></div>
            <div class="legend-item"><span class="legend-key">👌 OK sign</span><span>Toggle motor ON/OFF</span></div>
            <div class="legend-item"><span class="legend-key">🤙 YoYo sign</span><span>Run ALL motors</span></div>
            <div class="legend-item"><span class="legend-key">✋ STOP sign</span><span>Stop ALL motors</span></div>
        </div>
    </div>

    <script>
        function updateStatus() {
            fetch('/api/status')
                .then(r => r.json())
                .then(data => {
                    // Auth
                    const authEl = document.getElementById('auth-status');
                    if (data.authenticated) {
                        authEl.textContent = 'GRANTED';
                        authEl.className = 'auth-badge granted';
                    } else if (data.face_status === 'DENIED') {
                        authEl.textContent = 'DENIED';
                        authEl.className = 'auth-badge denied';
                    } else {
                        authEl.textContent = 'SCANNING';
                        authEl.className = 'auth-badge waiting';
                    }

                    // Selected motor
                    document.getElementById('selected-motor').textContent = (data.selected_motor + 1);

                    // Gesture
                    document.getElementById('current-gesture').textContent = data.current_gesture || '—';

                    // Motors
                    for (let i = 0; i < 3; i++) {
                        const card = document.getElementById('motor-' + i);
                        const status = document.getElementById('motor-status-' + i);
                        card.className = 'motor-card' +
                            (data.motors[i] ? ' active' : '') +
                            (data.selected_motor === i ? ' selected' : '');
                        status.textContent = data.motors[i] ? 'ON' : 'OFF';
                        status.className = 'motor-status ' + (data.motors[i] ? 'on' : 'off');
                    }
                })
                .catch(() => {});
        }
        setInterval(updateStatus, 300);
    </script>
</body>
</html>
"""

# ─── MEDIAPIPE SETUP ──────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils
hands    = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5,
    model_complexity=0,
)


# ─── HELPERS ──────────────────────────────────────────────────────────────────

def load_gesture_model():
    if os.path.isfile(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        print(f"[INFO] Gesture model loaded from {MODEL_PATH}")
        return model
    print("[WARN] No gesture model found.")
    return None


def load_face_model():
    if os.path.isfile(FACE_MODEL) and os.path.isfile(FACE_LABELS):
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read(FACE_MODEL)
        with open(FACE_LABELS, "rb") as f:
            labels = pickle.load(f)
        print(f"[INFO] Face model loaded from {FACE_MODEL}")
        return recognizer, labels
    print("[WARN] No face model found.")
    return None, None


def extract_features(hand_landmarks):
    lm = hand_landmarks.landmark
    base_x, base_y, base_z = lm[0].x, lm[0].y, lm[0].z
    feats = []
    for p in lm:
        feats.extend([p.x - base_x, p.y - base_y, p.z - base_z])
    return np.array(feats).reshape(1, -1)


def detect_rule_based(hand_landmarks):
    """
    Detect ALL gestures using hand landmark geometry.
    Returns: ONE, TWO, THREE, YOYO, OK, STOP, or None.
    """
    lm = hand_landmarks.landmark

    # ── Finger extension check ──
    # Index(8/6), Middle(12/10), Ring(16/14), Pinky(20/18)
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]
    extended = [lm[t].y < lm[p].y for t, p in zip(tips, pips)]
    index_up, middle_up, ring_up, pinky_up = extended
    count = sum(extended)

    # ── Thumb check ──
    # Thumb is extended if tip(4) is further from wrist(0) than IP(3)
    thumb_tip = lm[4]
    thumb_ip = lm[3]
    thumb_mcp = lm[2]
    wrist = lm[0]
    # Horizontal distance: thumb tip further out than thumb IP joint
    thumb_out = abs(thumb_tip.x - wrist.x) > abs(thumb_ip.x - wrist.x)

    # ── Distances ──
    thumb_index_dist = ((thumb_tip.x - lm[8].x)**2 + (thumb_tip.y - lm[8].y)**2) ** 0.5

    # ═══ STOP: Open palm — all 4 fingers up ═══
    if count >= 4:
        return "STOP"

    # ═══ YOYO / Shaka: Thumb + Pinky out, others curled ═══
    if thumb_out and pinky_up and not index_up and not middle_up:
        return "YOYO"

    # ═══ OK: Thumb and index tips touching, other fingers up ═══
    if thumb_index_dist < 0.05 and (middle_up or ring_up):
        return "OK"

    # ═══ Finger counting ═══
    if count == 1 and index_up:
        return "ONE"
    elif count == 2 and index_up and middle_up:
        return "TWO"
    elif count == 3 and index_up and middle_up and ring_up:
        return "THREE"

    return None


class GestureDebouncer:
    def __init__(self, hold_seconds=GESTURE_HOLD_SEC, cooldown=GESTURE_COOLDOWN):
        self.hold_seconds = hold_seconds
        self.cooldown = cooldown
        self.current = None
        self.start_time = None
        self.last_action_time = 0

    def update(self, gesture):
        now = time.time()
        if gesture is None:
            self.current = None
            self.start_time = None
            return None
        # New gesture or changed gesture
        if gesture != self.current:
            self.current = gesture
            self.start_time = now
            return None
        # Same gesture held long enough?
        if self.start_time and (now - self.start_time) >= self.hold_seconds:
            # Check cooldown
            if (now - self.last_action_time) < self.cooldown:
                return None
            self.last_action_time = now
            self.start_time = now  # allow re-trigger if kept holding
            confirmed = self.current
            return confirmed
        return None


# ─── FACE AUTH (headless) ─────────────────────────────────────────────────────

def run_face_auth(cap, face_recognizer, face_labels, face_cascade):
    """
    Run face auth frames. Returns True once authenticated.
    Updates the global output_frame for web streaming.
    """
    global output_frame, system_state
    REQUIRED_MATCHES = 3   # fewer matches needed for Pi camera
    match_streak = 0

    # Camera warm-up — wait up to 10s for camera to produce frames
    print("\n[AUTH] Face authentication required...")
    print(f"  Need {REQUIRED_MATCHES} consecutive matches.")
    print("[AUTH] Waiting for camera...")
    cam_ready = False
    for attempt in range(100):  # up to 10 seconds
        ret, frame = cap.read()
        if ret and frame is not None:
            cam_ready = True
            break
        time.sleep(0.1)
    if not cam_ready:
        print("[ERROR] Camera not accessible after 10s.")
        return False
    print("[AUTH] Camera ready!\n")

    fail_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            fail_count += 1
            if fail_count > 30:
                print("[ERROR] Camera lost — too many consecutive failures.")
                return False
            time.sleep(0.1)
            continue
        fail_count = 0

        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = frame.shape[:2]

        # Header overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 90), (10, 10, 15), -1)
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)

        detected = face_cascade.detectMultiScale(
            gray, scaleFactor=1.3, minNeighbors=5, minSize=(100, 100)
        )

        face_matched = False
        status_text = "SCANNING — show your face"

        for (x, y, fw, fh) in detected:
            face_roi = gray[y:y+fh, x:x+fw]
            face_roi = cv2.resize(face_roi, (200, 200))
            label, confidence = face_recognizer.predict(face_roi)

            cv2.putText(frame, f"Conf: {confidence:.0f}", (x, y + fh + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            if confidence < FACE_CONFIDENCE and label in face_labels:
                face_matched = True
                cv2.rectangle(frame, (x, y), (x+fw, y+fh), (50, 220, 100), 3)
                cv2.putText(frame, "MATCH", (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (50, 220, 100), 2)
                status_text = f"VERIFYING ({match_streak + 1}/{REQUIRED_MATCHES})"
            else:
                cv2.rectangle(frame, (x, y), (x+fw, y+fh), (50, 50, 220), 3)
                cv2.putText(frame, "NO MATCH", (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (50, 50, 220), 2)
                status_text = f"DENIED (conf: {confidence:.0f})"
                system_state["face_status"] = "DENIED"
            break

        match_streak = match_streak + 1 if face_matched else 0

        if match_streak >= REQUIRED_MATCHES:
            system_state["authenticated"] = True
            system_state["face_status"] = "GRANTED"
            cv2.putText(frame, "ACCESS GRANTED", (w // 2 - 140, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (50, 220, 100), 3)
            with frame_lock:
                output_frame = frame.copy()
            time.sleep(2)
            print("[AUTH] Face authenticated — ACCESS GRANTED")
            return True

        # Header text
        cv2.putText(frame, "FACE AUTH", (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 220, 180), 2)
        cv2.putText(frame, status_text, (15, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 180, 255), 2)

        # Progress bar
        progress = match_streak / REQUIRED_MATCHES
        bar_w = int((w - 40) * progress)
        cv2.rectangle(frame, (20, 75), (w - 20, 85), (40, 40, 40), -1)
        if bar_w > 0:
            cv2.rectangle(frame, (20, 75), (20 + bar_w, 85), (0, 220, 180), -1)

        # Scanning border
        t = int(time.time() * 4) % 4
        border_color = (0, 180, 255) if t % 2 == 0 else (0, 100, 180)
        cv2.rectangle(frame, (2, 2), (w-3, h-3), border_color, 2)

        with frame_lock:
            output_frame = frame.copy()

        time.sleep(0.03)  # ~30fps cap


# ─── MAIN GESTURE LOOP ───────────────────────────────────────────────────────

def run_gesture_control(cap, gesture_model, motors):
    """Main gesture detection loop — writes frames to output_frame."""
    global output_frame, system_state

    debouncer = GestureDebouncer()
    selected_motor = 0
    hold_progress = 0.0
    last_gesture_text = "---"
    last_gesture_color = (100, 100, 100)
    last_gesture_time = 0

    print("\n[SYSTEM] Gesture Control — STARTED")
    print("  Open browser: http://<PI_IP>:5000")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = frame.shape[:2]

        result = hands.process(rgb)
        gesture_raw = None
        hand_detected = False

        if result.multi_hand_landmarks:
            hand_detected = True
            for hlm in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hlm, mp_hands.HAND_CONNECTIONS)

                # Rule-based detection (handles ALL gestures now)
                gesture_raw = detect_rule_based(hlm)

                # Model-based fallback (only if rule didn't detect)
                if gesture_raw is None and gesture_model:
                    feats = extract_features(hlm)
                    proba = gesture_model.predict_proba(feats)[0]
                    max_conf = max(proba)
                    pred = gesture_model.predict(feats)[0]
                    if max_conf >= CONFIDENCE_THRESH and pred in ("YOYO", "OK", "STOP"):
                        gesture_raw = pred

                confirmed = debouncer.update(gesture_raw)

                if gesture_raw and debouncer.start_time:
                    elapsed = time.time() - debouncer.start_time
                    hold_progress = min(elapsed / GESTURE_HOLD_SEC, 1.0)
                else:
                    hold_progress = 0.0

                if confirmed:
                    print(f"\n>>> [GESTURE] ✅ CONFIRMED: {confirmed} <<<\n")

                    if confirmed == "ONE":
                        selected_motor = 0
                    elif confirmed == "TWO":
                        selected_motor = 1
                    elif confirmed == "THREE":
                        selected_motor = 2
                    elif confirmed == "OK":
                        motors.toggle(selected_motor)
                    elif confirmed == "YOYO":
                        motors.run_all()
                    elif confirmed == "STOP":
                        motors.stop_all()
        else:
            debouncer.update(None)
            hold_progress = 0.0

        # Update global state for web UI
        system_state["selected_motor"] = selected_motor
        system_state["motors"] = list(motors.state)
        if hand_detected and gesture_raw is None:
            system_state["current_gesture"] = "???"
        else:
            system_state["current_gesture"] = gesture_raw or "NONE"

        # Draw overlay on frame
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 50), (10, 10, 15), -1)
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)

        cv2.putText(frame, f"Motor: {selected_motor + 1}", (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 215, 0), 2)

        if hand_detected and gesture_raw is None:
            new_text = "???"
            new_color = (0, 0, 200)
        elif gesture_raw:
            new_text = gesture_raw
            new_color = (0, 220, 100)
            last_gesture_time = time.time()
        else:
            new_text = "---"
            new_color = (100, 100, 100)

        # Persist the label for LABEL_PERSIST_SEC
        if gesture_raw:
            last_gesture_text = new_text
            last_gesture_color = new_color
            last_gesture_time = time.time()
        elif (time.time() - last_gesture_time) > LABEL_PERSIST_SEC:
            last_gesture_text = new_text
            last_gesture_color = new_color

        cv2.putText(frame, f"Gesture: {last_gesture_text}", (200, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, last_gesture_color, 2)

        # Motor status
        for i in range(3):
            color = (50, 220, 100) if motors.state[i] else (80, 80, 80)
            label = f"M{i+1}:ON" if motors.state[i] else f"M{i+1}:OFF"
            cv2.putText(frame, label, (450 + i * 65, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Hold progress bar
        if hold_progress > 0:
            bar_w = int((w - 40) * hold_progress)
            cv2.rectangle(frame, (20, h - 15), (w - 20, h - 5), (40, 40, 40), -1)
            cv2.rectangle(frame, (20, h - 15), (20 + bar_w, h - 5), (0, 220, 180), -1)

        with frame_lock:
            output_frame = frame.copy()

        time.sleep(0.03)


# ─── FLASK ROUTES ─────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template_string(HTML_PAGE)


@app.route("/api/status")
def api_status():
    return jsonify(system_state)


def generate_frames():
    """MJPEG stream generator."""
    while True:
        with frame_lock:
            if output_frame is None:
                continue
            _, buffer = cv2.imencode(".jpg", output_frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
            frame_bytes = buffer.tobytes()
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")
        time.sleep(0.05)


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main_loop():
    """Background thread — handles face auth + gesture control."""
    gesture_model = load_gesture_model()
    face_recognizer, face_labels = load_face_model()
    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

    motors = MotorDriver(count=3)

    cap = CameraStream(width=FRAME_WIDTH, height=FRAME_HEIGHT)

    # Face auth gate
    if face_recognizer is not None:
        if not run_face_auth(cap, face_recognizer, face_labels, face_cascade):
            print("[SYSTEM] Access denied.")
            cap.release()
            if IS_RASPBERRY_PI:
                motors.cleanup()
            return
    else:
        system_state["authenticated"] = True
        system_state["face_status"] = "SKIPPED"
        print("[WARN] No face model — running without face auth.")

    # Gesture control
    run_gesture_control(cap, gesture_model, motors)

    cap.release()
    if IS_RASPBERRY_PI:
        motors.cleanup()


if __name__ == "__main__":
    # Start the processing loop in a background thread
    thread = threading.Thread(target=main_loop, daemon=True)
    thread.start()

    print("\n" + "=" * 50)
    print("  Web UI: http://0.0.0.0:5000")
    print("  Open on any device on same network")
    print("=" * 50 + "\n")

    # Start Flask (accessible from any device on the network)
    app.run(host="0.0.0.0", port=5000, threaded=True, debug=False)
