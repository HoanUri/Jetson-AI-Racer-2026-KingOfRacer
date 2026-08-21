# -*- coding: utf-8 -*-
"""
Script Chẩn đoán Chi tiết Lỗi Phần cứng JetRacer (I2C / Servo / ESC)
"""

import sys
import traceback

print("==================================================")
print(" 🔍 CHẨN ĐOÁN LỖI KẾT NỐI PHẦN CỨNG JETRACER ")
print("==================================================")

# 1. Kiểm tra bus I2C bằng smbus / i2cdetect
try:
    # pyrefly: ignore [missing-import]
    import smbus
    bus = smbus.SMBus(1)
    print("[1] SMBus(1): Đã mở cổng I2C bus 1 thành công.")
except Exception as e:
    print(f"[1] LỖI mở I2C bus 1: {e}")

# 2. Thử khởi tạo NvidiaRacecar và in chi tiết Lỗi (Traceback)
print("\n[2] Đang thử kết nối NvidiaRacecar()...")
try:
    from jetracer.nvidia_racecar import NvidiaRacecar
    car = NvidiaRacecar()
    print("--> [SUCCESS] Khởi tạo NvidiaRacecar THÀNH CÔNG!")
    print("--> Đang bẻ thử bánh lái...")
    car.steering = 0.5
    print("--> Góc lái đã đặt: 0.5")
    car.steering = 0.0
    print("--> Đã trả thẳng lái thành công!")
except Exception as e:
    print("\n--------------------------------------------------")
    print("❌ LỖI CHI TIẾT KHI KẾT NỐI NVIDIA RACECAR:")
    print("--------------------------------------------------")
    traceback.print_exc()
    print("--------------------------------------------------")

print("\n==================================================")
