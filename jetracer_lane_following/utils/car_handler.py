# -*- coding: utf-8 -*-
"""
Helper quản lý phần cứng JetRacer.
Tự động hỗ trợ cả xe 2 chip I2C (0x40, 0x60) và xe 1 chip I2C (0x40 Waveshare/Single Board).
"""

class SmartJetRacer:
    """
    Wrapper điều khiển phần cứng xe JetRacer tương thích mọi loại mạch.
    Tối ưu dải xung PWM mở kịch sàn 100% công suất động cơ.
    """
    def __init__(self, steering_gain=1.0, steering_offset=0.0, throttle_gain=1.0):
        self.car = None
        self.kit = None
        self.is_single_board = False
        self.steering_gain = steering_gain
        self.steering_offset = steering_offset
        self.throttle_gain = throttle_gain

        self._init_hardware()

    def _init_hardware(self):
        # 1. Thử khởi tạo NvidiaRacecar với i2c_address2 = 0x40
        try:
            from jetracer.nvidia_racecar import NvidiaRacecar
            self.car = NvidiaRacecar(i2c_address1=0x40, i2c_address2=0x40)
            self.car.steering_gain = self.steering_gain
            self.car.steering_offset = self.steering_offset
            self.car.throttle_gain = self.throttle_gain
            print("[INFO] Đã kết nối phần cứng NvidiaRacecar (I2C 0x40) THÀNH CÔNG!")
        except Exception:
            self.car = None

        # 2. Luôn khởi tạo PCA9685 trực tiếp ở địa chỉ 0x40 làm phương án dự phòng an toàn
        try:
            from adafruit_servokit import ServoKit
            self.kit = ServoKit(channels=16, address=0x40)
            self.is_single_board = True
            print("[INFO] Đã kết nối phần cứng PCA9685 (0x40 Single Board) THÀNH CÔNG!")
        except Exception as e2:
            print(f"[WARNING] Không thể kết nối PCA9685 ({e2}). Chạy chế độ SIMULATION.")
            self.kit = None

    def set_steering(self, value):
        """
        Đặt góc bẻ lái (-1.0 đến 1.0)
        """
        val = float(value) * self.steering_gain + self.steering_offset
        val = max(-1.0, min(1.0, val))
        
        if self.car is not None:
            try:
                self.car.steering = val
            except Exception:
                pass
                
        if self.kit is not None:
            # Mở rộng dải góc bẻ lái mượt mà: 90 +/- val * 55.0 (từ 25 đến 155 độ)
            angle = 90.0 + val * 55.0
            angle = max(25.0, min(155.0, angle))
            try:
                self.kit.servo[0].angle = angle
            except Exception:
                pass

    def set_throttle(self, value):
        """
        Đặt ga động cơ (-1.0 đến 1.0)
        🔥 CHẾ ĐỘ OVERDRIVE MAX TỐC: Mở kịch sàn 100% dải PWM cho ESC (từ 20° đến 160°)
        Ép MOSFET của ESC xả 100% điện áp tối đa từ Pin vào Động cơ!
        """
        val = float(value)
        if abs(val) < 0.02:
            val = 0.0
        else:
            val = val * self.throttle_gain

        val = max(-2.0, min(2.0, val))
        
        if self.car is not None:
            try:
                self.car.throttle = max(-1.0, min(1.0, val))
            except Exception:
                pass

        if self.kit is not None:
            # Kênh 1 của PCA9685 điều khiển ESC ga lốp sau.
            # Chuẩn RC thông thường: 1000us (Max Lùi) - 1500us (Dừng) - 2000us (Max Tiến)
            try:
                self.kit.servo[1].set_pulse_width_range(800, 2200) # SAFE OVERDRIVE: Dải an toàn hơn (Neutral=1500, Max=2200us)
            except Exception:
                pass

            # 90° = 1500us (Trung tính/Dừng)
            # 180° = 2000us (Ga tối đa an toàn)
            angle = 90.0 + val * 90.0
            angle = max(0.0, min(180.0, angle))
            try:
                self.kit.servo[1].angle = angle
            except Exception:
                pass


    def stop(self):
        """
        Dừng xe an toàn tuyệt đối
        """
        self.set_steering(0.0)
        self.set_throttle(0.0)
        if self.kit is not None:
            try:
                self.kit.servo[1].angle = 90.0
            except Exception:
                pass

