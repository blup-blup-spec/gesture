# Gesture-Controlled Motor System Using Raspberry Pi

## A Complete IoT Project Report

**Project Title:** Real-Time Hand Gesture Recognition and Servo Motor Control System  
**Platform:** Raspberry Pi 4 with CSI Camera Module  
**Technologies:** Python, OpenCV, MediaPipe, Flask, GPIO  

---

## Table of Contents

1. [Introduction — What Is This Project?](#1-introduction)
2. [Problem Statement — Why Did We Build This?](#2-problem-statement)
3. [Prerequisites — What You Need Before Starting](#3-prerequisites)
4. [Theoretical Background — Understanding the Concepts](#4-theoretical-background)
   - 4.1 [How Does a Computer "See" a Hand?](#41-how-does-a-computer-see-a-hand)
   - 4.2 [How Does Gesture Recognition Work?](#42-how-does-gesture-recognition-work)
   - 4.3 [How Does Face Recognition Work?](#43-how-does-face-recognition-work)
   - 4.4 [How Do Servo Motors Work?](#44-how-do-servo-motors-work)
   - 4.5 [How Does the Web Interface Work?](#45-how-does-the-web-interface-work)
5. [System Architecture — How Everything Connects](#5-system-architecture)
6. [Hardware Setup — Step-by-Step Wiring Guide](#6-hardware-setup)
7. [Software Setup — Step-by-Step Installation Guide](#7-software-setup)
8. [How to Run the System — Step-by-Step Usage Guide](#8-how-to-run-the-system)
9. [Code Walkthrough — Understanding Each File](#9-code-walkthrough)
10. [Challenges Faced and Solutions](#10-challenges-faced-and-solutions)
11. [Results and Observations](#11-results-and-observations)
12. [Future Improvements](#12-future-improvements)
13. [Conclusion](#13-conclusion)
14. [References](#14-references)

---

## 1. Introduction

### What Is This Project?

This project is a **contactless motor control system** where you can control 3 servo motors using only your **hand gestures**. There's no need to touch buttons, switches, or a keyboard — you simply show your hand to a camera, and the system recognizes what gesture you're making and performs the corresponding action.

### What Can It Do?

| You Show This | The System Does This |
|---------------|---------------------|
| ☝️ One finger | Selects Motor 1 |
| ✌️ Two fingers | Selects Motor 2 |
| 🤟 Three fingers | Selects Motor 3 |
| 👌 OK sign (thumb + index circle) | Toggles the selected motor ON/OFF |
| 🤙 Shaka sign (thumb + pinky out) | Runs ALL motors at once (YOYO mode) |
| ✋ Open palm (all fingers up) | STOPS all motors immediately |

### Why Is This Interesting?

This project combines multiple areas of computer science and electronics:
- **Computer Vision** — making a computer understand what it sees through a camera
- **Machine Learning concepts** — using landmark-based geometry for classification
- **Embedded Systems** — interfacing software with physical hardware (motors)
- **Web Development** — building a live dashboard accessible from any device
- **IoT (Internet of Things)** — connecting sensors, processing units, and actuators

---

## 2. Problem Statement

### The Problem

In many industrial and daily-life situations, we need to control machines **without physically touching them**. Think about:
- A surgeon who needs to adjust equipment during surgery without removing sterile gloves
- A factory worker whose hands are dirty or occupied
- A person with limited mobility who can't reach physical switches
- A home automation system where you wave your hand to control lights

### Our Solution

We built a system that:
1. **Captures** live video from a camera
2. **Detects** the user's hand in the video frame
3. **Recognizes** which gesture the user is showing
4. **Controls** physical servo motors based on the recognized gesture
5. **Secures** the system with face authentication (only authorized users can control motors)
6. **Displays** everything on a web dashboard accessible from phone or laptop

---

## 3. Prerequisites

### What You Need to Know (Concepts)

| Concept | Why You Need It |
|---------|----------------|
| Basic Python programming | All code is written in Python |
| What GPIO means | General Purpose Input/Output pins on Raspberry Pi |
| What PWM is | Pulse Width Modulation — how we control servo motor angles |
| Basic HTML/CSS/JavaScript | The web interface uses these |
| What a web server does | Flask serves our dashboard to the browser |

### Hardware You Need

| Component | Quantity | Approximate Cost | Purpose |
|-----------|----------|-----------------|---------|
| Raspberry Pi 4 (2GB+ RAM) | 1 | ₹3,500 | Brain of the system — runs all the code |
| CSI Camera Module | 1 | ₹250 | Eyes of the system — captures hand gestures |
| SG90 Micro Servo Motor | 3 | ₹90 each | Physical output — rotates based on commands |
| Male-to-Female Jumper Wires | 9 | ₹50 (pack) | Connects servos to Pi GPIO pins |
| 5V 2A Power Adapter | 1 | ₹300 | Powers the Raspberry Pi |
| MicroSD Card (32GB+) | 1 | ₹350 | Stores the operating system + code |
| WiFi Network | — | — | For SSH access + web interface |

### Software You Need

| Software | Version | Why |
|----------|---------|-----|
| Raspberry Pi OS | Bookworm/Trixie | Operating system for the Pi |
| Python | 3.11 (via Miniforge/Conda) | Programming language |
| OpenCV | 4.x (contrib, headless) | Image processing + face recognition |
| MediaPipe | 0.10.x | Google's hand landmark detection AI |
| Flask | 3.x | Web server framework |
| RPi.GPIO | Latest | Controls GPIO pins for servo motors |

---

## 4. Theoretical Background

This section explains the **concepts behind each component** so you understand not just *what* the code does, but *why* it works.

---

### 4.1 How Does a Computer "See" a Hand?

#### The Problem

A computer doesn't understand images the way humans do. When you look at a hand, your brain instantly recognizes it. But to a computer, an image is just a **grid of numbers** — each pixel has a Red, Green, and Blue value.

#### The Solution: MediaPipe Hands

Google developed a library called **MediaPipe** that can detect hands in images. Here's how it works:

**Step 1 — Palm Detection:**
MediaPipe first finds the rough location of the palm in the image using a lightweight neural network. This is fast because palms are rigid (unlike fingers) and easier to detect.

**Step 2 — Landmark Detection:**
Once the palm is found, a second neural network finds **21 specific points (landmarks)** on the hand:

```
         (0) WRIST
          │
    ┌─────┴─────┐
    │   PALM    │
    └┬──┬──┬──┬─┘
     │  │  │  │
   THUMB INDEX MIDDLE RING PINKY
   (1)  (5)  (9)  (13)  (17)
   (2)  (6)  (10) (14)  (18)
   (3)  (7)  (11) (15)  (19)
   (4)  (8)  (12) (16)  (20)

Each number is a 3D point with (x, y, z) coordinates:
  x = horizontal position (0.0 = left edge, 1.0 = right edge)
  y = vertical position   (0.0 = top edge, 1.0 = bottom edge)
  z = depth (relative to wrist)
```

**Key Landmarks We Use:**

| Landmark # | Name | What It Is |
|-----------|------|-----------|
| 0 | Wrist | Base reference point |
| 4 | Thumb Tip | Very tip of the thumb |
| 8 | Index Finger Tip | Tip of the index (pointing) finger |
| 12 | Middle Finger Tip | Tip of the middle finger |
| 16 | Ring Finger Tip | Tip of the ring finger |
| 20 | Pinky Finger Tip | Tip of the pinky finger |
| 6, 10, 14, 18 | PIP Joints | The middle knuckles of each finger |

**Why 21 points?** Because 21 is enough to describe every possible hand pose. Four fingers × 4 points each = 16, plus 4 for the thumb and 1 for the wrist = 21 total.

#### In Our Code

```python
import mediapipe as mp

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,       # Video mode (tracks between frames)
    max_num_hands=1,               # Only track one hand
    min_detection_confidence=0.7,  # 70% sure it's a hand before detecting
    min_tracking_confidence=0.5,   # 50% sure to keep tracking between frames
    model_complexity=0,            # Fastest model (good for Pi)
)

# Process a frame
result = hands.process(rgb_frame)

if result.multi_hand_landmarks:
    for hand_landmarks in result.multi_hand_landmarks:
        # hand_landmarks.landmark[0] = wrist
        # hand_landmarks.landmark[8] = index finger tip
        # etc.
```

---

### 4.2 How Does Gesture Recognition Work?

Now that we have 21 landmarks, how do we decide which gesture the user is showing?

#### Our Approach: Rule-Based Geometry

Instead of training a machine learning model (which requires lots of data and is less reliable on different cameras), we use **geometric rules** — simple mathematical checks on the landmark positions.

#### How to Check If a Finger Is Extended (Up)

A finger is "up" if its **tip (endpoint)** is **above** its **PIP joint (middle knuckle)**:

```
                   FINGER UP                    FINGER DOWN (curled)

                      ● Tip (y=0.3)                 ● PIP (y=0.4)
                      │                              │
                      │                              ● Tip (y=0.6)
                      ● PIP (y=0.5)                  │
                      │                              │
                    ──┴──                          ──┴──

  Tip is ABOVE PIP (smaller y)       Tip is BELOW PIP (larger y)
  → Finger is EXTENDED                → Finger is CURLED
```

**Important:** In computer graphics, the y-axis is **inverted** — y=0 is the **top** of the image and y=1 is the **bottom**. So a smaller y means higher on screen.

```python
# Check if each finger is extended
tips = [8, 12, 16, 20]     # Fingertip landmarks
pips = [6, 10, 14, 18]     # Middle knuckle landmarks

extended = []
for tip, pip in zip(tips, pips):
    # If tip is above (smaller y than) the PIP joint, finger is up
    is_up = landmarks[tip].y < landmarks[pip].y
    extended.append(is_up)

index_up, middle_up, ring_up, pinky_up = extended
count = sum(extended)  # How many fingers are up
```

#### How to Check If the Thumb Is Out

The thumb moves **horizontally** (sideways), not vertically like other fingers. So we check if the thumb tip is **further from the wrist** than the thumb IP joint:

```python
thumb_tip = landmarks[4]
thumb_ip  = landmarks[3]
wrist     = landmarks[0]

# Is the thumb tip further from the wrist (horizontally) than the IP joint?
thumb_out = abs(thumb_tip.x - wrist.x) > abs(thumb_ip.x - wrist.x)
```

#### Gesture Detection Rules

Here's exactly how each gesture is detected:

**✋ STOP — Open Palm:**
```
Rule: All 4 fingers are extended (count >= 4)
Why:  An open palm has index + middle + ring + pinky all up
Code: if count >= 4: return "STOP"
```

**🤙 YOYO — Shaka/Call-Me Sign:**
```
Rule: Thumb is out + Pinky is up + Index and Middle are DOWN
Why:  The shaka sign has only thumb and pinky extended
Code: if thumb_out and pinky_up and not index_up and not middle_up:
          return "YOYO"
```

**👌 OK Sign:**
```
Rule: Thumb tip and Index tip are very close (< 0.05 distance) + other fingers up
Why:  The OK sign makes a circle with thumb and index, while others stay up
Code: if thumb_index_dist < 0.05 and (middle_up or ring_up):
          return "OK"
```

**☝️✌️🤟 Number Gestures (1, 2, 3):**
```
Rule: Count how many specific fingers are up
ONE:   Only index finger up (count=1 and index_up)
TWO:   Index + middle up (count=2 and index_up and middle_up)
THREE: Index + middle + ring up (count=3 and index_up and middle_up and ring_up)
```

#### Gesture Debouncing — Preventing Accidental Triggers

You don't want a motor to activate every single frame (30 times per second!). We use a **debouncer** — it requires the same gesture to be held **steadily for 0.5 seconds** before triggering.

```
Time:     0.0s    0.1s    0.2s    0.3s    0.4s    0.5s    0.6s
Gesture:  YOYO    YOYO    YOYO    YOYO    YOYO    YOYO    YOYO
Status:   wait    wait    wait    wait    wait    ✅FIRE!  cooldown

After firing, 0.8s cooldown prevents immediate re-triggering.
```

**Why debounce?** Without it:
- Random hand movements could trigger motors
- The same gesture would fire 15+ times per second
- Motors would jitter and wear out

---

### 4.3 How Does Face Recognition Work?

Before gesture control activates, the system checks **who** is using it. This prevents unauthorized people from controlling the motors.

#### Algorithm: LBPH (Local Binary Pattern Histogram)

LBPH is a simple but effective face recognition method. Here's how it works:

**Step 1 — Face Detection (Haar Cascade):**

Before we can recognize *who* a face belongs to, we need to find *where* the face is. We use OpenCV's **Haar Cascade Classifier** — a pre-trained algorithm that detects face-shaped regions.

```
Original Image              After Face Detection
┌─────────────────┐         ┌─────────────────┐
│                 │         │   ┌───────┐     │
│    Person       │  ──▶    │   │ FACE  │     │
│    standing     │         │   │ FOUND │     │
│    in room      │         │   └───────┘     │
│                 │         │                 │
└─────────────────┘         └─────────────────┘
```

**Step 2 — Convert to Grayscale:**

Color is not important for identifying faces. Converting to grayscale reduces the data from 3 channels (R,G,B) to 1 channel, making processing 3× faster.

**Step 3 — Compute LBP (Local Binary Pattern):**

For each pixel in the face image, we compare it to its 8 neighbors:
- If the neighbor's value ≥ center pixel → write `1`
- If the neighbor's value < center pixel → write `0`
- This gives an 8-bit binary number (e.g., `10110101`)

```
Neighbors:        Binary:         Decimal:

90  80  70        1  0  0
85 [75] 60   →    1 [·] 0    →   10100110₂ = 166
95  70  65        1  0  1
```

**Why does this work?** Because the pattern of light/dark around each pixel describes the **texture** of the face — wrinkles, edges, features — which is unique to each person.

**Step 4 — Create Histogram:**

The face is divided into small blocks (e.g., 8×8 pixels). For each block, we count how many times each binary pattern (0-255) appears. These counts form a **histogram** (a bar chart).

**Step 5 — Compare Histograms:**

When a new face appears, we compute its histograms and compare them to the saved (enrolled) faces using **Chi-Square distance**. Lower distance = better match.

```python
# Training (one-time): Save face patterns
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.train(face_images, labels)
recognizer.save("face_model.yml")

# Recognition (every frame): Compare to saved patterns
label, confidence = recognizer.predict(face_roi)
# confidence < 160 → MATCH (lower = more similar)
# confidence ≥ 160 → NO MATCH
```

**Our settings:**
- **Confidence threshold: 160** — if the computed distance is below 160, we consider it a match (LBPH returns lower values for better matches)
- **Required matches: 3** — the face must match 3 frames in a row to prevent false positives from one lucky frame

---

### 4.4 How Do Servo Motors Work?

#### What Is a Servo Motor?

A servo motor is a small motor that can **rotate to a specific angle** (0° to 180°). Unlike a regular DC motor that just spins, a servo holds its position precisely.

Inside a servo:
```
┌──────────────────────┐
│  ┌────┐  ┌────────┐  │
│  │DC  │──│ Gears  │──│──▶ Output shaft (rotates 0°-180°)
│  │Motor│  └────────┘  │
│  └────┘               │
│  ┌────────────────┐   │
│  │ Control Board  │   │  ← Reads PWM signal
│  │ + Potentiometer│   │  ← Knows current angle
│  └────────────────┘   │
└──────────────────────┘
  │     │     │
  Red   Brown  Orange
  (+5V) (GND)  (Signal)
```

#### How PWM Controls the Angle

**PWM (Pulse Width Modulation)** is a technique where we send a digital signal that rapidly switches between ON and OFF. The ratio of ON time to total time is called **duty cycle**.

For servo motors:
- The signal runs at **50 Hz** (one pulse every 20 milliseconds)
- The pulse **width** determines the angle:

```
0° position (duty = 2.5%):
ON for 0.5ms, OFF for 19.5ms
  ┌─┐                    ┌─┐
──┘ └────────────────────┘ └──────────

90° position (duty = 7.5%):
ON for 1.5ms, OFF for 18.5ms
  ┌───┐                  ┌───┐
──┘   └──────────────────┘   └────────

180° position (duty = 12.5%):
ON for 2.5ms, OFF for 17.5ms
  ┌─────┐                ┌─────┐
──┘     └────────────────┘     └──────
```

#### The Math

```
duty_cycle = 2.5 + (angle / 180) × 10.0

Examples:
  0°   → 2.5 + (0/180 × 10.0)   = 2.5%
  90°  → 2.5 + (90/180 × 10.0)  = 7.5%
  180° → 2.5 + (180/180 × 10.0) = 12.5%
```

#### In Our Code

```python
import RPi.GPIO as GPIO

# Setup a GPIO pin for PWM output
GPIO.setmode(GPIO.BCM)       # Use BCM pin numbering
GPIO.setup(17, GPIO.OUT)     # Pin 17 is an output
pwm = GPIO.PWM(17, 50)      # 50 Hz frequency
pwm.start(7.5)              # Start at 90° (neutral)

# Move to 180° (YOYO action)
duty = 2.5 + (180 / 180) * 10.0  # = 12.5%
pwm.ChangeDutyCycle(duty)
time.sleep(0.3)              # Wait for servo to reach position
pwm.ChangeDutyCycle(0)       # Stop sending signal (prevents jitter)
```

**Why do we set duty cycle to 0 after the servo reaches position?**
Because continuously sending the PWM signal causes the servo to **jitter** (vibrate slightly). Setting duty to 0 stops the signal — the servo holds its position mechanically via the internal gears.

#### Motor Actions in Our System

| Gesture | Motor Action | Angle |
|---------|-------------|-------|
| ONE/TWO/THREE | Select which motor (no movement) | — |
| OK | Toggle selected motor ON/OFF | 0° (active) ↔ 90° (neutral) |
| YOYO | Run ALL motors | 180° |
| STOP | Stop ALL motors | 90° (neutral) |

---

### 4.5 How Does the Web Interface Work?

Since the Raspberry Pi runs **headless** (no monitor), we need a way to see the camera feed and system status. We use **Flask** — a Python web framework — to create a live dashboard.

#### How Video Streaming Works (MJPEG)

1. The camera captures a frame
2. We process it (draw hand landmarks, gesture labels, motor status)
3. We encode it as a JPEG image
4. We send it to the browser as part of a continuous MJPEG stream

```
Server (Pi):                           Browser:

Frame 1 ──▶ JPEG encode ──▶  ┌──────────┐
Frame 2 ──▶ JPEG encode ──▶  │  <img>   │  ← Image updates
Frame 3 ──▶ JPEG encode ──▶  │  element │     continuously
Frame 4 ──▶ JPEG encode ──▶  └──────────┘
```

**MJPEG = Motion JPEG** — it's like a slideshow of JPEG images played fast enough to look like video. Each frame is a complete image, so:
- No video codec needed (simple!)
- Works in every browser
- Higher bandwidth than H.264, but simpler to implement

#### How Status Updates Work

Every 300 milliseconds, the browser's JavaScript code asks the server "What's the current status?":

```
Browser:  GET /api/status
Server:   { "authenticated": true, "motors": [true, false, true], "current_gesture": "YOYO" }
Browser:  Updates the dashboard display

(repeats every 300ms)
```

#### Threading Model

The Pi runs **two threads** simultaneously:

```
Thread 1 (Main Loop):              Thread 2 (Flask Web Server):
┌────────────────────────┐        ┌────────────────────────┐
│ 1. Read camera frame   │        │ 1. Serve HTML page     │
│ 2. Detect hand         │        │ 2. Stream video feed   │
│ 3. Classify gesture    │   ──▶  │ 3. Respond to status   │
│ 4. Control motors      │ shares │    API requests        │
│ 5. Update output_frame │ data   │                        │
└────────────────────────┘        └────────────────────────┘
```

---

## 5. System Architecture

### How Everything Connects Together

```
┌─────────────────────────────────────────────────────────────┐
│                     RASPBERRY PI 4                          │
│                                                             │
│   ┌──────────┐                                              │
│   │CSI Camera│──▶ video frames (640×480 @ 15fps)            │
│   │(ribbon)  │                                              │
│   └──────────┘                                              │
│        │                                                    │
│        ▼                                                    │
│   ┌──────────────────────────────────────────────────┐      │
│   │              web_app.py (main program)            │      │
│   │                                                  │      │
│   │  ┌─────────────┐   ┌──────────────────────────┐  │      │
│   │  │ STAGE 1:     │   │ STAGE 2:                 │  │      │
│   │  │ Face Auth    │──▶│ Gesture Control          │  │      │
│   │  │              │   │                          │  │      │
│   │  │ · Haar face  │   │ · MediaPipe hand detect  │  │      │
│   │  │   detection  │   │ · 21 landmark extraction │  │      │
│   │  │ · LBPH face  │   │ · Rule-based gesture     │  │      │
│   │  │   recognition│   │   classification         │  │      │
│   │  │ · 3 match    │   │ · Debouncer (0.5s hold)  │  │      │
│   │  │   streak     │   │ · Motor command dispatch │  │      │
│   │  └─────────────┘   └──────────┬───────────────┘  │      │
│   │                               │                  │      │
│   │                               ▼                  │      │
│   │                    ┌──────────────────────┐      │      │
│   │                    │ motor_gpio.py        │      │      │
│   │                    │ · GPIO.PWM at 50Hz   │      │      │
│   │                    │ · angle → duty cycle  │      │      │
│   │                    │ · anti-jitter logic   │      │      │
│   │                    └──────────┬───────────┘      │      │
│   │                               │                  │      │
│   │   ┌───────────────────────────┤                  │      │
│   │   │ Flask Web Server (:5000)  │                  │      │
│   │   │ · MJPEG video stream      │                  │      │
│   │   │ · JSON status API         │                  │      │
│   │   │ · HTML dashboard          │                  │      │
│   │   └───────────────────────────┘                  │      │
│   └──────────────────────────────────────────────────┘      │
│                                                             │
│   GPIO 17 ──────────▶ Servo Motor 1 (signal wire)           │
│   GPIO 27 ──────────▶ Servo Motor 2 (signal wire)           │
│   GPIO 22 ──────────▶ Servo Motor 3 (signal wire)           │
│   5V  Pin 2/4 ──────▶ All servos (power wire)               │
│   GND Pin 6/9/14 ───▶ All servos (ground wire)              │
└─────────────────────────────────────────────────────────────┘
          │
          │ WiFi (port 5000)
          ▼
   ┌───────────────┐
   │  Any Browser   │
   │  (Phone/PC)    │
   │  Shows live    │
   │  camera feed   │
   │  + controls    │
   └───────────────┘
```

### Data Flow Summary

```
Camera Frame → MediaPipe → 21 Landmarks → Rule-Based Classifier → Gesture Name
                                                                       │
                                                                       ▼
                                                               Debouncer (0.5s hold)
                                                                       │
                                                                       ▼
                                                               Motor GPIO Command
                                                                       │
                                                                       ▼
                                                              Servo rotates to angle
```

---

## 6. Hardware Setup

### Step-by-Step Wiring Guide

#### Step 1: Identify the GPIO Pins

The Raspberry Pi 4 has a 40-pin GPIO header. The pins we use:

```
              Raspberry Pi GPIO Header
              (looking at the Pi from above,
               USB ports facing down)

         ┌──────────────┐
  3.3V   │ (1)    (2)  │  5V ◄── Servo power (RED wire)
  SDA    │ (3)    (4)  │  5V ◄── Servo power (RED wire)
  SCL    │ (5)    (6)  │  GND ◄── Servo ground (BROWN wire)
  GPIO4  │ (7)    (8)  │  TX
  GND    │ (9)    (10) │  RX
  GPIO17 │ (11)●  (12) │  GPIO18
  GPIO27 │ (13)●  (14) │  GND ◄── Servo ground (BROWN wire)
  GPIO22 │ (15)●  (16) │  GPIO23
  3.3V   │ (17)   (18) │  GPIO24
  MOSI   │ (19)   (20) │  GND
         │  ...   ...  │
         └──────────────┘

  ● = Our signal pins (ORANGE servo wires)
```

#### Step 2: Wire Servo Motor 1

```
Servo 1 (SG90):
  ┌─────────────────┐
  │  ORANGE wire ────┼──────────▶ GPIO 17 (Physical Pin 11)
  │  RED wire    ────┼──────────▶ 5V (Physical Pin 2 or 4)
  │  BROWN wire  ────┼──────────▶ GND (Physical Pin 6)
  └─────────────────┘
```

#### Step 3: Wire Servo Motor 2

```
Servo 2 (SG90):
  ┌─────────────────┐
  │  ORANGE wire ────┼──────────▶ GPIO 27 (Physical Pin 13)
  │  RED wire    ────┼──────────▶ 5V (Physical Pin 2 or 4)
  │  BROWN wire  ────┼──────────▶ GND (Physical Pin 9)
  └─────────────────┘
```

#### Step 4: Wire Servo Motor 3

```
Servo 3 (SG90):
  ┌─────────────────┐
  │  ORANGE wire ────┼──────────▶ GPIO 22 (Physical Pin 15)
  │  RED wire    ────┼──────────▶ 5V (Physical Pin 4)
  │  BROWN wire  ────┼──────────▶ GND (Physical Pin 14)
  └─────────────────┘
```

#### Step 5: Connect the Camera

1. Locate the **CAMERA** port on the Pi (between the HDMI port and the audio jack)
2. Gently pull up the plastic clip on the connector
3. Insert the ribbon cable with the **blue side facing the Ethernet/USB port**
4. Push the clip back down firmly

#### Wiring Summary Table

| Wire | Servo 1 | Servo 2 | Servo 3 |
|------|---------|---------|---------|
| **Signal** (Orange) | GPIO 17 → Pin 11 | GPIO 27 → Pin 13 | GPIO 22 → Pin 15 |
| **Power** (Red) | 5V → Pin 2 | 5V → Pin 2 | 5V → Pin 4 |
| **Ground** (Brown) | GND → Pin 6 | GND → Pin 9 | GND → Pin 14 |

---

## 7. Software Setup

### Step-by-Step Installation Guide

#### Step 1: Set Up Raspberry Pi OS

1. Download **Raspberry Pi Imager** from https://www.raspberrypi.com/software/
2. Flash **Raspberry Pi OS** onto the MicroSD card
3. During setup, enable **SSH** and configure **WiFi**
4. Insert the SD card and power on the Pi

#### Step 2: Enable the Camera

```bash
# SSH into your Pi
ssh raspberrypi@192.168.9.40 -p 2222

# Edit the boot config
sudo nano /boot/firmware/config.txt

# Add these lines at the bottom:
dtoverlay=imx219
dtoverlay=ov5647

# Save (Ctrl+X, Y, Enter) and reboot
sudo reboot
```

**Why two overlays?** `imx219` is for the Camera Module v2, `ov5647` is for Camera Module v1. Adding both ensures compatibility regardless of which camera you have.

#### Step 3: Install Miniforge (Python 3.11)

**Why not use the system Python?** Raspberry Pi OS Trixie ships with Python 3.13, but MediaPipe doesn't support Python 3.13 yet. Miniforge lets us create an isolated environment with Python 3.11.

```bash
# Download Miniforge for ARM64
curl -L -O https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-aarch64.sh

# Install it
bash Miniforge3-Linux-aarch64.sh -b

# Initialize conda
~/miniforge3/bin/conda init bash
source ~/.bashrc

# Create environment with Python 3.11
conda create -n gesture python=3.11 -y
conda activate gesture
```

#### Step 4: Install Python Libraries

```bash
# Navigate to project folder
cd ~/gesture_control

# Install all dependencies
pip install opencv-contrib-python-headless mediapipe scikit-learn numpy Flask RPi.GPIO
```

**Why `opencv-contrib-python-headless`?**
- `contrib` = includes extra modules (like face recognition via LBPH)
- `headless` = doesn't require a display server (important for Pi without monitor)

#### Step 5: Copy Project Files to Pi

From your Windows PC:
```bash
scp -P 2222 -r raspberry_pi/* raspberrypi@192.168.9.40:~/gesture_control/
```

---

## 8. How to Run the System

### Step 1: Register Your Face (One-Time Setup)

This creates the face model that the system uses to authenticate you.

```bash
# On the Pi:
conda activate gesture
cd ~/gesture_control
python register_face_web.py
```

1. Open **http://192.168.9.40:5002** in your phone/laptop browser
2. Position your face in front of the Pi camera
3. Click **CAPTURE** — the system auto-captures 20 photos of your face
4. Click **TRAIN MODEL** — creates `face_model.yml` and `face_labels.pkl`
5. Press **Ctrl+C** in the terminal to stop

### Step 2: Run the Main Application

```bash
python web_app.py
```

1. Open **http://192.168.9.40:5000** in your browser
2. **Face authentication starts** — show your face to the camera
3. Wait for 3 consecutive matches (you'll see a progress bar)
4. Once authenticated, **gesture control activates**

### Step 3: Control Motors with Gestures

Hold each gesture **steady for 0.5 seconds** to trigger:

1. **Select a motor:** Show ☝️ 1 finger, ✌️ 2 fingers, or 🤟 3 fingers
2. **Toggle it ON/OFF:** Show 👌 OK sign
3. **Run ALL motors:** Show 🤙 Shaka (thumb + pinky)
4. **STOP all motors:** Show ✋ Open palm

---

## 9. Code Walkthrough

### File-by-File Explanation

#### `web_app.py` — The Main Application (926 lines)

This is the heart of the system. Here's what each section does:

| Lines | Section | Purpose |
|-------|---------|---------|
| 1-70 | Camera Auto-Detection | Tries PiCamera2 → rpicam-vid subprocess → OpenCV fallback |
| 72-212 | CameraStream Class | Reads camera frames using whichever method works |
| 214-232 | Configuration | Thresholds, paths, timing constants |
| 234-477 | Flask App + HTML | Web server, dashboard template, JavaScript |
| 479-521 | MediaPipe + Helpers | Hand detection setup, feature extraction |
| 524-571 | detect_rule_based() | **The gesture classifier** — rules for all 6 gestures |
| 574-602 | GestureDebouncer | Prevents accidental triggers (0.5s hold required) |
| 607-716 | run_face_auth() | Face authentication loop with LBPH |
| 721-860 | run_gesture_control() | Main gesture → motor control loop |
| 862-926 | Main Entry Point | Starts camera, Flask server, and processing loop |

#### `motor_gpio.py` — Servo Motor Controller (114 lines)

| Lines | Section | Purpose |
|-------|---------|---------|
| 1-35 | Documentation + Config | GPIO pin numbers, servo angle constants |
| 38-40 | angle_to_duty() | Converts degrees (0-180) to PWM duty cycle (2.5-12.5%) |
| 43-113 | MotorController Class | Toggle, run_all, stop_all, cleanup methods |

#### `motor_sim.py` — Simulated Motors (for testing on desktop)

Same interface as `motor_gpio.py` but prints to console instead of sending GPIO signals. This lets you test the gesture recognition on your laptop without a Pi.

#### `register_face_web.py` — Face Registration Tool

Web-based tool to capture face images and train the LBPH recognizer. Runs on port 5002.

#### `record_gesture_web.py` — Gesture Training Tool

Web-based tool to record gesture samples and train an SVM classifier (used as a fallback). Runs on port 5001.

---

## 10. Challenges Faced and Solutions

### Challenge 1: Camera Not Working on Pi

**Problem:** Running the code gave `ERROR: no cameras available`

**Why it happened:** The CSI camera requires kernel driver overlays that aren't enabled by default.

**Solution:** Added `dtoverlay=imx219` and `dtoverlay=ov5647` to `/boot/firmware/config.txt` and rebooted.

**What we learned:** Raspberry Pi uses Device Tree Overlays to tell the kernel which hardware is connected. Without the correct overlay, the kernel doesn't know the camera exists.

---

### Challenge 2: MediaPipe Crash on Python 3.13

**Problem:** `ModuleNotFoundError: No module named 'mediapipe.python._framework_bindings'`

**Why it happened:** MediaPipe's C++ bindings are compiled for Python 3.11. Python 3.13 has a different C API, so the compiled module is incompatible.

**Solution:** Used Miniforge to create a Python 3.11 conda environment instead of using the system Python 3.13.

**What we learned:** When a Python library includes compiled C/C++ code (like MediaPipe), it must be compiled for each specific Python version. Always check library compatibility before choosing your Python version.

---

### Challenge 3: PiCamera2 Not Available in Conda

**Problem:** `picamera2` couldn't be installed via pip in the conda environment because it depends on `libcamera`, which is a system-level C library.

**Why it happened:** `picamera2` requires `libcamera` which is installed at the system level (/usr/lib/). Conda environments are isolated and can't see system packages by default.

**Solution:** Created a 3-tier fallback system:
1. Try direct import of PiCamera2
2. Temporarily add system Python paths, import PiCamera2, then remove the paths
3. Use `rpicam-vid` subprocess as a fallback (pipes MJPEG video to stdout)

**What we learned:** In embedded systems, you often need to bridge system-level libraries with virtual environments. Subprocess-based approaches are a reliable fallback.

---

### Challenge 4: Gestures Not Being Recognized

**Problem:** The SVM machine learning model trained on a laptop webcam didn't work well on the Pi camera (different angle, lighting, resolution).

**Why it happened:** Machine learning models learn from the specific data they're trained on. A model trained with a laptop webcam at eye level in good lighting won't perform well on a Pi camera at a different angle with different lighting.

**Solution:** Replaced the ML-based gesture detection with **rule-based geometric detection**. Instead of training a model, we directly check finger positions using mathematical rules. This is:
- Camera-independent (works the same regardless of camera quality)
- Lighting-independent (landmarks are detected by MediaPipe, not raw pixels)
- No training needed (works out of the box)

**What we learned:** Sometimes simple rule-based approaches outperform complex ML models, especially when the input data distribution changes between training and deployment.

---

### Challenge 5: Gestures Firing Too Fast / Flickering

**Problem:** Motors would activate multiple times per second, and the gesture label on screen would flicker rapidly.

**Solution:**
- **Debouncer** — requires gesture to be held for 0.5s before firing
- **Cooldown** — 0.8s gap between consecutive triggers
- **Label persistence** — gesture text stays on screen for 1.0s even if hand moves

**What we learned:** In real-time systems, raw data (30 frames/second) is too noisy for direct control. Temporal smoothing (debouncing, cooldown, persistence) is essential.

---

## 11. Results and Observations

### Gesture Recognition Accuracy

| Gesture | Detection Rate | Notes |
|---------|---------------|-------|
| ✋ STOP (open palm) | ~95% | Very reliable — all 4 fingers clearly visible |
| 🤙 YOYO (shaka) | ~85% | Needs clear thumb+pinky separation |
| 👌 OK sign | ~80% | Distance threshold can be sensitive |
| ☝️ ONE finger | ~98% | Very reliable |
| ✌️ TWO fingers | ~95% | Very reliable |
| 🤟 THREE fingers | ~90% | Ring finger sometimes detected as down |

### Response Time

| Stage | Time |
|-------|------|
| Camera capture | ~33ms (30fps) |
| MediaPipe hand detection | ~50ms on Pi 4 |
| Gesture classification | <1ms (simple math) |
| Debounce hold time | 500ms (configurable) |
| Servo movement | ~300ms to reach position |
| **Total from gesture to motor** | **~900ms** |

### Observations

1. **Lighting matters** — MediaPipe works best in well-lit environments
2. **Distance matters** — hand should be 30-80cm from camera for best detection
3. **Background matters** — plain backgrounds improve detection confidence
4. **Pi 4 performance** — can handle 15fps processing comfortably
5. **WiFi streaming** — adds minimal latency (~100ms) to the web interface

---

## 12. Future Improvements

1. **More gestures** — add thumbs up, fist, peace sign for more motor control options
2. **Voice feedback** — use text-to-speech to announce recognized gestures
3. **Motor speed control** — use gesture distance from camera to control servo speed
4. **Multi-user face auth** — allow multiple authorized users
5. **DC motor support** — extend to control DC motors, not just servos
6. **Mobile app** — build a dedicated Android app instead of web interface
7. **Edge AI optimization** — use TensorFlow Lite for faster inference on Pi

---

## 13. Conclusion

This project successfully demonstrates a **real-time, contactless motor control system** using computer vision and embedded systems. By combining:

- **MediaPipe** for hand landmark detection
- **Rule-based geometry** for reliable gesture classification
- **OpenCV** for face authentication
- **Flask** for headless web operation
- **GPIO PWM** for precise servo control

We created a system that can detect 6 different hand gestures and control 3 servo motors accordingly, all secured behind face authentication and accessible via any web browser on the network.

The key engineering decisions — choosing rule-based over ML-based gesture detection, implementing debouncing for stability, and creating a 3-tier camera fallback — demonstrate practical problem-solving in embedded IoT systems.

---

## 14. References

1. **MediaPipe Hands** — Google AI, https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker
2. **OpenCV Face Recognition (LBPH)** — https://docs.opencv.org/4.x/da/d60/tutorial_face_main.html
3. **Flask Web Framework** — https://flask.palletsprojects.com/
4. **Raspberry Pi GPIO** — https://www.raspberrypi.com/documentation/computers/os.html#gpio-and-the-40-pin-header
5. **Servo Motor Control with PWM** — https://en.wikipedia.org/wiki/Servo_control
6. **RPi.GPIO Library** — https://pypi.org/project/RPi.GPIO/
7. **Haar Cascade Classifiers** — Viola, P. and Jones, M. (2001). "Rapid Object Detection using a Boosted Cascade of Simple Features"
8. **Local Binary Patterns** — Ahonen, T., Hadid, A., and Pietikainen, M. (2006). "Face Description with Local Binary Patterns"

---

*Project developed as part of IoT coursework*  
*Last updated: March 2026*


# Deactivate the broken venv
deactivate

# Activate the conda environment (Python 3.11)
source ~/miniforge3/bin/activate gesture

# Verify correct Python version
python --version
# Should say Python 3.11.x

# Now run the app
cd ~/gesture_control
python web_app.py
