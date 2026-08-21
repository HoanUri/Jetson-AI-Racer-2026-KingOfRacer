"""
Bộ điều khiển Phần cứng Actuator và Điều khiển Góc lái PID cho JetRacer.
Điều khiển I2C PCA9685 Servo (Steering) và ESC Motor (Throttle).
Hỗ trợ cơ chế Fallback tự động khi chạy Benchmark thử nghiệm trên PC.
"""

import time
import numpy as np
from config.settings import (
    I2C_BUS, PCA9685_ADDRESS, STEERING_CHANNEL, THROTTLE_CHANNEL,
    STEERING_CENTER, STEERING_GAIN, STEERING_OFFSET,
    PID_KP, PID_KI, PID_KD
)

# Thử import adafruit_servokit
HAS_HARDWARE = False
try:
    from adafruit_servokit import ServoKit
    HAS_HARDWARE = True
except ImportError:
    HAS_HARDWARE = False


class PIDController:
    """
    Bộ điều khiển PID (Proportional-Integral-Derivative) tính toán góc lái mượt mà.
    """
    def __init__(self, kp: float = PID_KP, ki: float = PID_KI, kd: float = PID_KD):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.prev_error = 0.0
        self.integral = 0.0
        self.last_time = time.time()

    def compute(self, error: float) -> float:
        now = time.time()
        dt = max(now - self.last_time, 1e-4)
        
        self.integral += error * dt
        derivative = (error - self.prev_error) / dt
        
        output = (self.kp * error) + (self.ki * self.integral) + (self.kd * derivative)
        
        self.prev_error = error
        self.last_time = now
        
        return float(np.clip(output, -1.0, 1.0))

    def reset(self):
        self.prev_error = 0.0
        self.integral = 0.0
        self.last_time = time.time()


class JetRacerController:
    """
    Interface phần cứng JetRacer chuyển đổi giá trị góc lái [-1.0, 1.0] và tốc độ [0.0, 1.0] sang xung PWM PCA9685.
    """
    def __init__(self):
        self.pid = PIDController()
        self.current_steering = 0.0
        self.current_throttle = 0.0
        self.is_hardware = False

        if HAS_HARDWARE:
            try:
                self.kit = ServoKit(channels=16, address=PCA9685_ADDRESS)
                self.is_hardware = True
                print("[JetRacerController] Kết nối phần cứng PCA9685 I2C thành công.")
            except Exception as e:
                print(f"[JetRacerController] Không thể khởi tạo phần cứng PCA9685 ({e}). Sử dụng chế độ Mock.")
                self.is_hardware = False
        else:
            print("[JetRacerController] Chưa cài adafruit_servokit. Chạy chế độ Mock.")

    def set_steering(self, value: float):
        """
        Thiết lập giá trị góc lái [-1.0, 1.0] (Trái: -1.0, Thẳng: 0.0, Phải: 1.0).
        """
        value = float(np.clip(value, -1.0, 1.0))
        self.current_steering = value
        
        if self.is_hardware:
            # Map [-1.0, 1.0] sang góc servo [0, 180] độ
            angle = 90.0 + (value * STEERING_GAIN * 45.0) + STEERING_OFFSET
            angle = float(np.clip(angle, 0.0, 180.0))
            self.kit.servo[STEERING_CHANNEL].angle = angle

    def set_throttle(self, value: float):
        """
        Thiết lập tốc độ động cơ [0.0, 1.0] (Dừng: 0.0, Tiến: 1.0).
        """
        value = float(np.clip(value, -1.0, 1.0))
        self.current_throttle = value

        if self.is_hardware:
            self.kit.continuous_servo[THROTTLE_CHANNEL].throttle = value

    def set_control(self, steering: float, throttle: float):
        """
        Gửi đồng thời lệnh góc lái và tốc độ.
        """
        self.set_steering(steering)
        self.set_throttle(throttle)

    def stop(self):
        """
        Phanh khẩn cấp: ngắt ga và đưa góc lái về vị trí trung tâm.
        """
        self.set_control(0.0, 0.0)
        print("[JetRacerController] Đã áp dụng DỪNG XE (STOP).")

    def get_status(self) -> str:
        return f"steer={self.current_steering:+.2f}, throttle={self.current_throttle:.2f}"
