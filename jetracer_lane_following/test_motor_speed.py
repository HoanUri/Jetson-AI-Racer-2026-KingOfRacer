# -*- coding: utf-8 -*-
"""
SCRIPT TEST THỬ NGHIỆM VẬN TỐC QUAY LỐP SAU DÙNG PHẦN MỀM (MOTOR SPEED BENCHMARK)
Cho phép người dùng bấm phím thử nghiệm ngay mức ga:
  [1] Mức Ga Chuẩn 1.0 (100% Throttle)
  [2] Mức Ga Overdrive 1.2 (120% Throttle)
  [3] Mức Ga Overdrive 1.5 (150% Throttle)
  [4] Mức Ga CỰC ĐẠI 2.0 (200% Overdrive - KỊCH TRẦN 2500us / 2.5ms PWM)
Tự động quay bánh sau trong 3 giây rồi ngắt động cơ an toàn!
"""

import os
import sys
import time

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import config
from utils.car_handler import SmartJetRacer

def run_motor_test():
    print("\n" + "=" * 85)
    print(" 🏎️ CÔNG CỤ TEST VẬN TỐC QUAY ĐỘNG CƠ LỐP SAU (JETRACER MOTOR BENCHMARK)")
    print("=" * 85)
    print("⚠️ KHUYÊN DÙNG: Hãy kê 2 bánh sau của xe nhấc lên khỏi mặt đất trước khi test!")
    print("------------------------------------------------------------------------")
    print("  [1] Chạy thử Mức Ga Chuẩn 1.0 (100% Throttle tiêu chuẩn)")
    print("  [2] Chạy thử Mức Ga Overdrive 1.2 (120% Throttle)")
    print("  [3] Chạy thử Mức Ga Overdrive 1.5 (150% Throttle)")
    print("  [4] Chạy thử Mức Ga CỰC ĐẠI 2.0 (200% Overdrive - XẢ FULL 2500us / 2.5ms PWM)")
    print("  [5] Tùy chỉnh mức ga khác (Nhập số từ 0.10 đến 2.00)")
    print("  [Q] Thoát")
    print("------------------------------------------------------------------------")

    try:
        car = SmartJetRacer(
            steering_gain=config.JETRACER_CONFIG["steering_gain"],
            steering_offset=config.JETRACER_CONFIG["steering_offset"],
            throttle_gain=1.0 # Ta điều khiển trực tiếp dải throttle
        )
    except Exception as e:
        print(f"[ERROR] Lỗi khi kết nối phần cứng xe: {e}")
        return

    while True:
        try:
            choice = input("\n👉 Nhập lựa chọn chế độ test (1/2/3/4/5 hoặc Q để thoát): ").strip().lower()
            
            if choice in ['q', 'quit', 'exit']:
                print("👋 Đã thoát công cụ test motor.")
                break
                
            throttle_val = 1.0
            mode_name = "Chuẩn 1.0"
            
            if choice == "1":
                throttle_val = 1.00
                mode_name = "Chuẩn 1.0 (100% Throttle)"
            elif choice == "2":
                throttle_val = 1.20
                mode_name = "Overdrive 1.2 (120% Throttle)"
            elif choice == "3":
                throttle_val = 1.50
                mode_name = "Overdrive 1.5 (150% Throttle)"
            elif choice == "4":
                throttle_val = 2.00
                mode_name = "CỰC ĐẠI 2.0 (200% Overdrive - FULL 2500us / 2.5ms PWM)"
            elif choice == "5":
                custom_str = input("   --> Nhập mức ga mong muốn (VD: 0.8 hoặc 1.8): ").strip()
                try:
                    throttle_val = float(custom_str)
                    mode_name = f"Tùy chỉnh {throttle_val:.2f}"
                except ValueError:
                    print("⚠️ Mức ga không hợp lệ. Sử dụng mức ga mặc định 1.0.")
                    throttle_val = 1.0
            else:
                print("⚠️ Lựa chọn không hợp lệ, hãy bấm 1, 2, 3, 4, 5 hoặc Q.")
                continue

            input(f"\n🚀 SẴN SÀNG TEST [{mode_name}]! Nhấn ENTER để kích hoạt bánh sau quay trong 3 giây... ")
            
            print(f"🔥 [KÍCH HOẠT] Đang quay bánh sau với Mức Ga: {throttle_val:.2f} ({mode_name})...")
            
            # Kích hoạt động cơ
            car.set_throttle(throttle_val)
            
            # Đếm ngược 3 giây
            for sec in range(3, 0, -1):
                print(f"   ⏱️ Đang thử nghiệm... {sec}s")
                time.sleep(1.0)
                
            # Ngắt động cơ an toàn
            car.stop()
            print(f"✅ [AN TOÀN] Đã ngắt động cơ thành công!\n")
            print("-" * 75)

        except KeyboardInterrupt:
            print("\n\n[SAFETY] Ngắt khẩn cấp bằng Ctrl+C!")
            car.stop()
            break
        except Exception as e:
            print(f"[ERROR] Phát sinh lỗi trong quá trình test: {e}")
            car.stop()
            break

    car.stop()

if __name__ == "__main__":
    run_motor_test()
