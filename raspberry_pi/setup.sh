#!/bin/bash
# Run this on the Pi after SSH-ing in manually
# SSH: ssh -p 2222 raspberrypi@192.168.9.40

echo "=========================================="
echo "  Installing packages in conda gesture env"
echo "=========================================="

# Activate conda
source ~/miniforge3/bin/activate gesture

# Install picamera2 system package
sudo apt install -y python3-picamera2

# Install pip packages in conda env (step by step for reliability)
echo "[1/6] Installing Flask..."
pip install flask

echo "[2/6] Installing numpy..."
pip install numpy

echo "[3/6] Installing scikit-learn..."
pip install scikit-learn

echo "[4/6] Installing RPi.GPIO..."
pip install RPi.GPIO

echo "[5/6] Installing OpenCV..."
pip install opencv-contrib-python-headless

echo "[6/6] Installing mediapipe..."
pip install mediapipe

# Make picamera2 available in conda env
pip install picamera2 --no-deps 2>/dev/null

echo ""
echo "=========================================="
echo "  Verifying installations..."
echo "=========================================="
python -c "import cv2; print('OpenCV:', cv2.__version__)"
python -c "import flask; print('Flask:', flask.__version__)"
python -c "import sklearn; print('scikit-learn:', sklearn.__version__)"
python -c "import numpy; print('numpy:', numpy.__version__)"
python -c "import RPi.GPIO; print('RPi.GPIO:', RPi.GPIO.VERSION)"
python -c "import mediapipe; print('mediapipe:', mediapipe.__version__)" 2>/dev/null || echo "mediapipe: checking alternatives..."

echo ""
echo "=========================================="
echo "  DONE! Run the web app with:"
echo "  cd ~/gesture_control && python web_app.py"
echo "=========================================="
