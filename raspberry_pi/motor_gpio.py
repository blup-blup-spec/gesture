"""
Servo Motor Controller — Real GPIO (Raspberry Pi)
===================================================
Controls real servo motors via PWM on Raspberry Pi GPIO pins.
Drop-in replacement for motor_sim.py when running on Pi.

Wiring (per servo):
  Servo Red    → 5V (Pin 2 or 4)
  Servo Brown  → GND (Pin 6, 9, 14, 20, 25, 30, 34, or 39)
  Servo Orange → GPIO signal pin (see SERVO_PINS below)

Default GPIO pins:
  Servo 1 → GPIO 17 (Pin 11)
  Servo 2 → GPIO 27 (Pin 13)
  Servo 3 → GPIO 22 (Pin 15)

Servo PWM:
  Frequency  : 50 Hz
  Duty cycle : 2.5%  = 0°   (full left)
               7.5%  = 90°  (center / neutral)
               12.5% = 180° (full right)
"""

import RPi.GPIO as GPIO
import time


# ─── CONFIG ────────────────────────────────────────────────────────────────────
SERVO_PINS = [17, 27, 22]   # GPIO BCM pin numbers for each servo

# Servo positions (degrees)
SERVO_NEUTRAL = 90    # resting position
SERVO_ACTIVE  = 0     # triggered position (rotate to 0°)
SERVO_ALL     = 180   # YoYo "run all" position
# ───────────────────────────────────────────────────────────────────────────────


def angle_to_duty(angle):
    """Convert 0-180 degrees to PWM duty cycle (2.5 to 12.5)."""
    return 2.5 + (angle / 180.0) * 10.0


class MotorController:
    def __init__(self, count=3):
        self.count  = count
        self.state  = [False] * count
        self.angles = [SERVO_NEUTRAL] * count

        # Setup GPIO
        GPIO.setmode(GPIO.BCM)
        GPIO.setwarnings(False)

        self.pwm = []
        for i in range(count):
            pin = SERVO_PINS[i]
            GPIO.setup(pin, GPIO.OUT)
            pwm = GPIO.PWM(pin, 50)  # 50Hz for servo control
            pwm.start(angle_to_duty(SERVO_NEUTRAL))
            self.pwm.append(pwm)
            time.sleep(0.1)

        print(f"[SERVO] GPIO initialised — {count} servos on pins {SERVO_PINS[:count]}")
        self._print_state()

    def toggle(self, index):
        """Toggle a servo between neutral (90°) and active (0°)."""
        if index >= self.count:
            print(f"[SERVO] Invalid index: {index}")
            return

        self.state[index] = not self.state[index]
        angle = SERVO_ACTIVE if self.state[index] else SERVO_NEUTRAL
        self._set_angle(index, angle)

    def run_all(self):
        """Rotate ALL servos to 180° — YoYo action."""
        for i in range(self.count):
            self.state[i] = True
            self._set_angle(i, SERVO_ALL)

    def stop_all(self):
        """Return all servos to neutral — STOP action."""
        for i in range(self.count):
            self.state[i] = False
            self._set_angle(i, SERVO_NEUTRAL)

    def _set_angle(self, index, angle):
        self.angles[index] = angle
        duty = angle_to_duty(angle)

        self.pwm[index].ChangeDutyCycle(duty)
        time.sleep(0.3)   # give servo time to reach position
        self.pwm[index].ChangeDutyCycle(0)  # stop jitter

        self._print_state()

    def cleanup(self):
        """Call on exit to release GPIO."""
        print("[SERVO] Cleaning up GPIO...")
        for p in self.pwm:
            p.stop()
        GPIO.cleanup()
        print("[SERVO] Cleanup done.")

    def _print_state(self):
        status = []
        for i in range(self.count):
            angle = self.angles[i]
            state = "ACTIVE" if self.state[i] else "NEUTRAL"
            duty  = angle_to_duty(angle)
            pin   = SERVO_PINS[i]
            status.append(f"Servo{i+1}(GPIO{pin})={angle:3}° ({state}, duty={duty:.1f}%)")
        print(f"[SERVO] {' | '.join(status)}")
