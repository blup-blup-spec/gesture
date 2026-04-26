"""
Servo Motor Simulator
======================
Simulates servo PWM control for laptop testing.
On Raspberry Pi, replace marked sections with real RPi.GPIO PWM calls.

Servo PWM basics:
  Frequency  : 50 Hz
  Duty cycle : 2.5%  = 0°   (full left)
               7.5%  = 90°  (center / neutral)
               12.5% = 180° (full right)

Laptop  →  prints angle + duty cycle to terminal
Pi      →  uncomment the RPi.GPIO section below
"""

import time


# Servo angle → duty cycle conversion
def angle_to_duty(angle):
    """Convert 0-180 degrees to PWM duty cycle (2.5 to 12.5)."""
    return 2.5 + (angle / 180.0) * 10.0


# Servo positions
SERVO_NEUTRAL = 90    # degrees — resting position
SERVO_ACTIVE  = 0     # degrees — triggered position (rotate to 0°)
SERVO_ALL     = 180   # degrees — YoYo "run all" position


class MotorSimulator:
    def __init__(self, count=3):
        self.count  = count
        self.state  = [False] * count          # False = neutral, True = active
        self.angles = [SERVO_NEUTRAL] * count  # current angle per servo

        # ── Pi setup (uncomment on Pi) ──────────────────
        # import RPi.GPIO as GPIO
        # SERVO_PINS = [17, 27, 22]   # one GPIO pin per servo
        # GPIO.setmode(GPIO.BCM)
        # self.pwm = []
        # for pin in SERVO_PINS:
        #     GPIO.setup(pin, GPIO.OUT)
        #     pwm = GPIO.PWM(pin, 50)   # 50Hz for servo
        #     pwm.start(angle_to_duty(SERVO_NEUTRAL))
        #     self.pwm.append(pwm)
        # ────────────────────────────────────────────────

        print(f"[SERVO] Simulator initialised — {count} servos at {SERVO_NEUTRAL}° (neutral)")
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
        """Return all servos to neutral."""
        for i in range(self.count):
            self.state[i] = False
            self._set_angle(i, SERVO_NEUTRAL)

    def _set_angle(self, index, angle):
        self.angles[index] = angle
        duty = angle_to_duty(angle)

        # ── Pi replacement (uncomment on Pi) ────────────
        # self.pwm[index].ChangeDutyCycle(duty)
        # time.sleep(0.3)   # give servo time to reach position
        # self.pwm[index].ChangeDutyCycle(0)  # stop jitter
        # ────────────────────────────────────────────────

        self._print_state()

    def cleanup(self):
        """Call on exit to release GPIO (Pi only)."""
        # ── Pi cleanup (uncomment on Pi) ─────────────────
        # for p in self.pwm:
        #     p.stop()
        # GPIO.cleanup()
        # ─────────────────────────────────────────────────
        print("[SERVO] Cleanup done.")

    def _print_state(self):
        status = []
        for i in range(self.count):
            angle = self.angles[i]
            state = "ACTIVE" if self.state[i] else "NEUTRAL"
            duty  = angle_to_duty(angle)
            status.append(f"Servo{i+1}={angle:3}° ({state}, duty={duty:.1f}%)")
        print(f"[SERVO] {' | '.join(status)}")
