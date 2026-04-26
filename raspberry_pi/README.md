# 🍓 Raspberry Pi Setup

This folder contains everything needed to run the gesture-controlled motor system
on a **Raspberry Pi 4** in **headless mode** (no monitor required).

## Files

| File | Purpose |
|------|---------|
| `web_app.py` | Main app — Flask web interface + camera + gestures + motors |
| `motor_gpio.py` | Real servo control via RPi.GPIO PWM |
| `motor_sim.py` | Simulated motors (fallback for desktop testing) |
| `record_gesture_web.py` | Web-based gesture training (port 5001) |
| `register_face_web.py` | Web-based face registration (port 5002) |
| `gesture_model.pkl` | Trained gesture SVM model (fallback) |
| `face_model.yml` | Trained LBPH face model |
| `face_labels.pkl` | Face label mapping |
| `requirements.txt` | Python dependencies |
| `setup.sh` | Automated setup script |
| `RASPBERRY_PI_GUIDE.md` | Detailed deployment guide |

## Quick Start

### 1. Copy files to Pi
```bash
scp -P 2222 -r ./* raspberrypi@192.168.9.40:~/gesture_control/
```

### 2. Setup environment on Pi
```bash
# Install Miniforge (Python 3.11)
curl -L -O https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-aarch64.sh
bash Miniforge3-Linux-aarch64.sh -b
~/miniforge3/bin/conda init bash
source ~/.bashrc

# Create environment
conda create -n gesture python=3.11 -y
conda activate gesture
pip install -r requirements.txt
```

### 3. Register your face (one-time)
```bash
python register_face_web.py
# Open http://192.168.9.40:5002 in browser
```

### 4. Run the app
```bash
python web_app.py
# Open http://192.168.9.40:5000 in browser
```

## Wiring

| Servo | GPIO Pin | Physical Pin | Wire Color |
|-------|----------|-------------|------------|
| Servo 1 | GPIO 17 | Pin 11 | Orange (signal) |
| Servo 2 | GPIO 27 | Pin 13 | Orange (signal) |
| Servo 3 | GPIO 22 | Pin 15 | Orange (signal) |
| All servos | 5V | Pin 2/4 | Red (power) |
| All servos | GND | Pin 6/9/14 | Brown (ground) |

## Gesture Commands

| Gesture | Action |
|---------|--------|
| ✋ Open palm (STOP) | Stop all motors |
| 🤙 Shaka sign (YOYO) | Run all motors |
| 👌 OK sign | Toggle selected motor |
| ☝️ One finger | Select motor 1 |
| ✌️ Two fingers | Select motor 2 |
| 🤟 Three fingers | Select motor 3 |
