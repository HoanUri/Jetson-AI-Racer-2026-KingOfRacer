"""
Script Kiểm thử Benchmark Độ trễ & FPS cho Pipeline JetRacer Smart City.
Tạo các khung hình giả lập mô phỏng tình huống đô thị (biển báo, đèn giao thông, vạch dừng)
và đo đạc chính xác end-to-end latency cũng như FPS của toàn bộ pipeline.
"""

import time
import sys
import argparse
import numpy as np
import cv2
from pathlib import Path

# Đảm bảo UTF-8 Encoding cho stdout trên Windows Terminal
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Thêm thư mục gốc dự án vào PYTHONPATH
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import DEFAULT_ENGINE_PATH, LOG_FILE_PATH, CLASSES
from perception.trt_yolo import TRTYolov8
from perception.distance_estimator import DistanceEstimator, TemporalFilter
from navigation.fsm import SmartCityFSM, FSMState
from controller.jetracer_controller import JetRacerController
from logger.telemetry import TelemetryLogger


def create_synthetic_frame(scenario_idx: int) -> np.ndarray:
    """
    Tạo khung hình giả lập 640x480 mô phỏng camera xe tự hành với làn đường và các biển báo/đèn.
    """
    frame = np.full((480, 640, 3), (80, 80, 80), dtype=np.uint8)  # Nền đường nhựa xám

    # Vẽ vạch kẻ làn đường (màu trắng)
    cv2.line(frame, (100, 480), (280, 200), (255, 255, 255), 8)
    cv2.line(frame, (540, 480), (360, 200), (255, 255, 255), 8)

    # Thêm các thành phần kịch bản giao lộ dựa theo index khung hình
    if scenario_idx in range(10, 25):
        # Vạch dừng Stop line
        cv2.rectangle(frame, (150, 360), (490, 380), (255, 255, 255), -1)
        # Biểu tượng đèn đỏ
        cv2.circle(frame, (500, 100), 25, (0, 0, 255), -1)
        cv2.putText(frame, "RED LIGHT", (450, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    elif scenario_idx in range(25, 40):
        # Đèn xanh & Biển hiệu lệnh rẽ phải
        cv2.circle(frame, (500, 100), 25, (0, 255, 0), -1)
        cv2.rectangle(frame, (100, 100), (180, 180), (255, 0, 0), -1)
        cv2.putText(frame, "TURN RIGHT", (90, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
    elif scenario_idx >= 40:
        # Vùng đích End zone
        cv2.rectangle(frame, (200, 250), (440, 450), (0, 255, 255), 4)
        cv2.putText(frame, "END ZONE", (250, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    return frame


def run_benchmark(num_frames: int = 50, mock: bool = True):
    print("=" * 70)
    print(" KIEM THU BENCHMARK HE THONG JETRACER SMART CITY ")
    print("=" * 70)

    # 1. Khởi tạo các Module Pipeline
    perception = TRTYolov8(engine_path=DEFAULT_ENGINE_PATH, force_mock=mock)
    temporal_filter = TemporalFilter()
    distance_estimator = DistanceEstimator()
    fsm = SmartCityFSM()
    controller = JetRacerController()
    logger = TelemetryLogger(log_path=LOG_FILE_PATH)

    latencies_ms = []
    fps_list = []

    print(f"\n[Benchmark] Dang chay vong lap kiem thu tren {num_frames} khung hinh...\n")

    for i in range(num_frames):
        t_frame_start = time.perf_counter()

        # Công đoạn 1: Nguồn ảnh
        frame = create_synthetic_frame(i)

        # Công đoạn 2: Nhận diện AI (TRT YOLOv8)
        det_result = perception.infer(frame)
        raw_detections = det_result["detections"]

        # Công đoạn 3: Lọc nhiễu & Phân tích khoảng cách
        filtered_dets = temporal_filter.update(raw_detections)
        scene = distance_estimator.analyze_scene(filtered_dets)

        # Công đoạn 4: Điều hướng FSM State Machine
        simulated_lane_steering = float(np.sin(i * 0.2) * 0.2)
        steering, throttle, decision, event = fsm.update(scene, simulated_lane_steering)

        # Công đoạn 5: Thực thi lệnh phần cứng
        controller.set_control(steering, throttle)

        # Đo đạc độ trễ end-to-end
        t_frame_end = time.perf_counter()
        total_latency_ms = (t_frame_end - t_frame_start) * 1000.0
        fps = 1000.0 / max(total_latency_ms, 1e-3)

        latencies_ms.append(total_latency_ms)
        fps_list.append(fps)

        # Ghi log Telemetry
        sign_info = scene["sign"]["class_name"] if scene["sign"] else "none"
        conf_info = scene["sign"].get("temporal_confidence", scene["sign"]["confidence"]) if scene["sign"] else 0.0
        control_str = controller.get_status()

        logger.log(
            fps=fps,
            sign=sign_info,
            confidence=conf_info,
            decision=decision,
            latency_ms=total_latency_ms,
            control_output=control_str,
            event=event
        )

        if (i + 1) % 10 == 0 or i == num_frames - 1:
            print(f"Khung hinh {i+1:02d}/{num_frames} | "
                  f"Latency: {total_latency_ms:.2f} ms | "
                  f"FPS: {fps:.1f} | "
                  f"FSM State: {fsm.state.name} | "
                  f"Decision: {decision} | "
                  f"Event: {event}")

    # Đóng luồng
    controller.stop()
    logger.close()

    # -------------------------------------------------------------
    # Tổng hợp Kết quả & Đánh giá Tiêu chuẩn
    # -------------------------------------------------------------
    avg_latency = float(np.mean(latencies_ms))
    p95_latency = float(np.percentile(latencies_ms, 95))
    avg_fps = float(np.mean(fps_list))

    print("\n" + "=" * 70)
    print(" KET QUA BENCHMARK TONG HOP ")
    print("=" * 70)
    print(f"Do tre trung binh (End-to-End Latency): {avg_latency:.2f} ms")
    print(f"Do tre Phan vi 95 (95th Percentile)   : {p95_latency:.2f} ms")
    print(f"Toc do khung hinh trung binh (FPS)    : {avg_fps:.1f} FPS")
    print(f"File Log Telemetry ghi tai            : {LOG_FILE_PATH}")
    print("-" * 70)

    # Đánh giá ràng buộc cuộc thi
    latency_pass = p95_latency <= 300.0
    fps_pass = avg_fps >= 20.0

    print(f"Kiem tra Tieu chuan 1: Latency <= 300 ms -> {'[DAT / PASSED]' if latency_pass else '[KHONG DAT]'}")
    print(f"Kiem tra Tieu chuan 2: FPS >= 20 FPS      -> {'[DAT / PASSED]' if fps_pass else '[KHONG DAT]'}")
    print("=" * 70)

    return latency_pass and fps_pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Kiểm thử Benchmark JetRacer Smart City")
    parser.add_argument("--no-mock", action="store_true", help="Sử dụng mô hình PyTorch/TRT thật thay vì mock")
    args = parser.parse_args()

    success = run_benchmark(num_frames=50, mock=not args.no_mock)
    sys.exit(0 if success else 1)
