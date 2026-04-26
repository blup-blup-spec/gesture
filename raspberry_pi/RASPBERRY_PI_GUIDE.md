# Raspberry Pi 4 Deployment Guide
# Sign Motor Control System — GPIO Servo Setup

## Hardware Required

| Component         | Qty | Notes                              |
|-------------------|-----|------------------------------------|
| Raspberry Pi 4    | 1   | 2GB+ RAM                          |
| SG90 Servo Motors | 3   | Or any 5V hobby servo             |
| USB Webcam        | 1   | Pi Camera also works               |
| Jumper Wires      | 9   | Male-to-Female                     |
| Breadboard        | 1   | Optional, for clean wiring         |
| 5V 2A+ Power      | 1   | External for servos (recommended)  |

---

## Wiring Diagram

```
Raspberry Pi 4 GPIO Header (BCM numbering)
┌──────────────────────────────────────────┐
│  3V3  (1)  ●  ●  (2)  5V ──────┐       │
│  SDA  (3)  ●  ●  (4)  5V       │       │
│  SCL  (5)  ●  ●  (6)  GND ─────┤       │
│  GP4  (7)  ●  ●  (8)  TX       │       │
│       (9)  ●  ●  (10) RX       │       │
│  GP17 (11) ●──────── Servo 1 signal    │
│  GP18 (12) ●  ●  (13)                  │
│  GP27 (13) ●──────── Servo 2 signal    │
│       (14) ●  ●  (15)                  │
│  GP22 (15) ●──────── Servo 3 signal    │
│       ... remaining pins ...            │
└──────────────────────────────────────────┘
```

### Per Servo Wiring

```
Each SG90 servo has 3 wires:
  ┌─────────────────────────────────────────┐
  │  SERVO WIRE    →  CONNECT TO            │
  ├─────────────────────────────────────────┤
  │  Red (VCC)     →  5V (Pin 2 or 4)      │
  │  Brown (GND)   →  GND (Pin 6/9/14)     │
  │  Orange (SIG)  →  GPIO Pin (see below) │
  └─────────────────────────────────────────┘

  Servo 1:  Orange → GPIO 17 (Pin 11)
  Servo 2:  Orange → GPIO 27 (Pin 13)
  Servo 3:  Orange → GPIO 22 (Pin 15)
```

### ⚠️ Power Warning

> If running 3 servos, use an EXTERNAL 5V power supply
> for the servos (share GND with Pi). The Pi's 5V pin
> can only supply ~1A, and 3 servos under load draw more.
>
> External supply wiring:
>   External 5V  → Servo Red wires
>   External GND → Servo Brown wires + Pi GND

---

## Software Setup on Raspberry Pi

### Step 1 — Install OS
```bash
# Use Raspberry Pi OS (Bullseye or Bookworm) 32-bit
# Flash via Raspberry Pi Imager
# Enable SSH + WiFi during flashing
```

### Step 2 — System dependencies
```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y python3-pip python3-venv
sudo apt install -y libatlas-base-dev libjasper-dev
sudo apt install -y libhdf5-dev libharfbuzz-dev liblapack-dev
sudo apt install -y libcamera-dev libcap-dev
```

### Step 3 — Create virtual environment
```bash
cd ~
mkdir gesture_control && cd gesture_control
python3 -m venv venv
source venv/bin/activate
```

### Step 4 — Install Python packages
```bash
# OpenCV (Pi-optimised)
pip install opencv-contrib-python-headless

# MediaPipe (Pi version)
pip install mediapipe-rpi4

# If mediapipe-rpi4 not available, use tflite-runtime:
# pip install tflite-runtime
# (requires code modification — see notes below)

# Other dependencies
pip install scikit-learn numpy RPi.GPIO
```

### Step 5 — Copy project files
```bash
# From your Windows machine, use SCP:
# (run this on Windows PowerShell)
scp -r "c:\IOT PROJECTS\gesture\*" pi@<PI_IP>:~/gesture_control/

# Files to copy:
#   main_1.py
#   motor_gpio.py
#   motor_sim.py
#   record_gesture_1.py
#   register_face.py
#   gesture_model.pkl    (trained on desktop)
#   face_model.yml       (trained on desktop)
#   face_labels.pkl      (trained on desktop)
```

### Step 6 — Run the system
```bash
source venv/bin/activate
cd ~/gesture_control

# Option A: Use models trained on desktop (recommended)
python main_1.py

# Option B: Retrain on Pi (if gestures don't work well)
python register_face.py     # re-register face
python record_gesture_1.py  # re-record gestures
python main_1.py            # run
```

---

## GPIO Pin Reference

```
┌───────────┬──────────┬────────────────┐
│ Servo     │ GPIO Pin │ Physical Pin   │
├───────────┼──────────┼────────────────┤
│ Servo 1   │ GPIO 17  │ Pin 11         │
│ Servo 2   │ GPIO 27  │ Pin 13         │
│ Servo 3   │ GPIO 22  │ Pin 15         │
│ Power 5V  │ —        │ Pin 2 or 4     │
│ Ground    │ —        │ Pin 6, 9, 14   │
└───────────┴──────────┴────────────────┘
```

To change GPIO pins, edit `motor_gpio.py`:
```python
SERVO_PINS = [17, 27, 22]   # change these to your pins
```

---

## Performance Tips for 2GB Pi

1. Use `model_complexity=0` in MediaPipe (already set)
2. Reduce frame size: set `FRAME_WIDTH=320` and `FRAME_HEIGHT=240`
3. Close other apps before running
4. Use `opencv-contrib-python-headless` (no GUI overhead)
5. Run directly on Pi desktop (not over SSH X forwarding)

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| "Camera not accessible" | Check `ls /dev/video*`, try `video0` or `video1` |
| Servos jittering         | Use external power, or add `ChangeDutyCycle(0)` after move |
| MediaPipe slow           | Reduce resolution, use `model_complexity=0` |
| GPIO permission denied   | Run with `sudo python main_1.py` or add user to gpio group |
| "No module RPi.GPIO"     | `pip install RPi.GPIO` |
