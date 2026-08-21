# -*- coding: utf-8 -*-
"""
Bộ điều khiển PID (Proportional-Integral-Derivative) cho xe JetRacer.
Tính toán góc bẻ lái mượt mà dựa trên sai số tọa độ tâm đường.
"""

import time

class PIDController:
    """
    Class điều khiển PID dành cho hệ thống lái xe tự hành.
    """
    def __init__(self, Kp=0.85, Ki=0.0, Kd=0.12, output_limits=(-1.0, 1.0)):
        """
        Khởi tạo các hệ số PID và giới hạn đầu ra.
        """
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.min_output, self.max_output = output_limits
        
        self.reset()

    def reset(self):
        """
        Reset biến trạng thái của PID.
        """
        self.integral = 0.0
        self.previous_error = 0.0
        self.last_time = None

    def update(self, error, dt=None):
        """
        Tính toán giá trị điều khiển PID từ độ sai lệch error (target_x - center_x).
        
        Args:
            error (float): Độ sai lệch (-1.0 đến 1.0)
            dt (float, optional): Khoảng thời gian giữa 2 lần tính toán.
            
        Returns:
            float: Giá trị điều khiển góc lái đã qua clamping (-1.0 đến 1.0)
        """
        current_time = time.time()
        
        if dt is None:
            if self.last_time is None:
                dt = 0.033 # Mặc định tương đương ~30 FPS
            else:
                dt = current_time - self.last_time
                if dt <= 0:
                    dt = 1e-5
                    
        self.last_time = current_time

        # 1. Thành phần Tỷ lệ (P)
        p_term = self.Kp * error

        # 2. Thành phần Tích phân (I) với Anti-Windup
        self.integral += error * dt
        # Giới hạn tích phân tránh bão hòa
        self.integral = max(-1.0, min(1.0, self.integral))
        i_term = self.Ki * self.integral

        # 3. Thành phần Vi phân (D)
        derivative = (error - self.previous_error) / dt if dt > 0 else 0.0
        d_term = self.Kd * derivative
        
        self.previous_error = error

        # Tổng hợp đầu ra PID
        output = p_term + i_term + d_term

        # Clamping giới hạn góc lái đầu ra trong khoảng cho phép
        output = max(self.min_output, min(self.max_output, output))
        return output
