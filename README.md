# 🤖 Gesture-Controlled Motor System (IoT)

A contactless motor control system using **Computer Vision (MediaPipe/OpenCV)** and **Raspberry Pi**. Control physical servo motors with hand gestures and secure the system with **Face Recognition** authentication.

## 🚀 Key Features

- **Gesture Control**: Use 6 distinct hand gestures to select and control 3 independent servo motors.
- **Face Authentication**: Secures the system so only enrolled users can control the hardware.
- **Web Dashboard**: A live Flask-based interface to monitor the camera feed and motor status from any device.
- **Edge Processing**: Optimized for Raspberry Pi 4 using **MediaPipe** for ultra-fast hand landmark detection.

---

## 📸 How It Works

### 1. Recognition Logic
The system uses **MediaPipe** to detect 21 landmarks on your hand. Geometric rules calculate finger extension and tip proximity to classify gestures in real-time.

### 2. Gesture Commands

| You Show | Hand Shape | Action |
| :--- | :--- | :--- |
| **✋ STOP** | Open palm | STOPS all motors immediately |
| **🤙 YOYO** | Shaka sign | Runs ALL motors at once |
| **👌 OK** | Thumb+index circle | Toggles the selected motor ON/OFF |
| **☝️ ONE** | Index finger | Selects Motor 1 |
| **✌️ TWO** | Two fingers | Selects Motor 2 |
| **🤟 THREE** | Three fingers | Selects Motor 3 |

---

## 🛠️ System Architecture

- **Hardware**: Raspberry Pi 4, CSI Camera, SG90 Servo Motors.
- **Software**: Python 3.11, MediaPipe, OpenCV (LBPH for Face ID), Flask, RPi.GPIO.
- **Communication**: The Pi hosts a web server on port `5000` providing an MJPEG video stream and JSON status updates.

---

## 📂 Project Structure

```text
gesture/
├── 📄 PROJECT_DOCUMENTATION.md    # Detailed technical report & theory
├── 🖥️ windows/                     # Desktop version for testing
│   ├── main_1.py                  # Main app with GUI window
│   ├── record_gesture_1.py        # Gesture training tool
│   └── register_face.py           # Face enrollment tool
│
└── 🍓 raspberry_pi/                # Production Pi version (headless)
    ├── web_app.py                 # Main Flask server
    ├── motor_gpio.py              # Hardware PWM control
    ├── record_gesture_web.py      # Browser-based training
    └── setup.sh                   # Automated installation script
```

---

## 🔧 Quick Setup

1. **Hardware**: Connect servos to GPIO pins 17, 27, and 22.
2. **Environment**: Install dependencies using the provided `setup.sh` or `requirements.txt`.
3. **Face ID**: Run `register_face_web.py` to enroll your face.
4. **Launch**: Run `web_app.py` and open `http://<pi-ip>:5000` in your browser.

*For full step-by-step instructions and wiring diagrams, see [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md).*
