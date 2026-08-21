# -*- coding: utf-8 -*-
"""
Luồng Chạy Chính Thời Gian Thực cho JetRacer Smart City Challenge 2026.
Tích hợp Camera Stream, TensorRT YOLOv8 Engine, ResNet18 Road Follower, Lane Detector,
Temporal Filtering, FSM Navigation, PCA9685 Hardware Controller và Async Telemetry Logger.
"""

import time
import argparse
import sys
import cv2
import numpy as np
from pathlib import Path
import threading
from flask import Flask, Response

# --- Thiết lập Web Server (Flask) ---
app = Flask(__name__)
global_visual_frame = None
global_is_running = False

def generate_frames():
    global global_visual_frame
    while True:
        if global_visual_frame is None:
            time.sleep(0.1)
            continue
        
        # Chuyển đổi khung hình sang JPEG
        ret, buffer = cv2.imencode('.jpg', global_visual_frame)
        if not ret:
            continue
            
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return '''
    <html>
      <head>
        <title>JetRacer HUD Stream</title>
        <style>
          body { background-color: #121212; color: white; display: flex; flex-direction: column; align-items: center; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; margin-top: 20px; }
          .container { display: flex; flex-direction: column; align-items: center; background: rgba(255, 255, 255, 0.05); padding: 20px; border-radius: 16px; box-shadow: 0 4px 30px rgba(0, 0, 0, 0.5); backdrop-filter: blur(5px); border: 1px solid rgba(255, 255, 255, 0.1); }
          h1 { margin-top: 0; font-size: 24px; text-shadow: 0 0 10px rgba(255, 255, 255, 0.3); }
          img { border: 2px solid #333; border-radius: 8px; max-width: 100%; height: auto; box-shadow: 0 0 20px rgba(0,0,0,0.8); margin-bottom: 20px; }
          .controls { display: flex; gap: 20px; }
          button { padding: 15px 40px; font-size: 18px; font-weight: bold; border: none; border-radius: 8px; cursor: pointer; transition: all 0.3s ease; text-transform: uppercase; letter-spacing: 1px; color: white; outline: none; }
          .btn-start { background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%); box-shadow: 0 4px 15px rgba(56, 239, 125, 0.4); }
          .btn-start:hover { transform: translateY(-2px); box-shadow: 0 6px 20px rgba(56, 239, 125, 0.6); }
          .btn-start:active { transform: translateY(1px); }
          .btn-stop { background: linear-gradient(135deg, #cb2d3e 0%, #ef473a 100%); box-shadow: 0 4px 15px rgba(239, 71, 58, 0.4); }
          .btn-stop:hover { transform: translateY(-2px); box-shadow: 0 6px 20px rgba(239, 71, 58, 0.6); }
          .btn-stop:active { transform: translateY(1px); }
          .status { margin-top: 15px; font-size: 16px; font-weight: bold; color: #ef473a; }
        </style>
        <script>
          function sendCommand(cmd) {
            fetch('/api/' + cmd, { method: 'POST' })
              .then(response => response.json())
              .then(data => {
                const statusEl = document.getElementById('status-text');
                if (data.is_running) {
                  statusEl.innerText = 'STATUS: RUNNING';
                  statusEl.style.color = '#38ef7d';
                } else {
                  statusEl.innerText = 'STATUS: STOPPED';
                  statusEl.style.color = '#ef473a';
                }
              });
          }
        </script>
      </head>
      <body>
        <div class="container">
          <h1>JetRacer Smart City - Live HUD</h1>
          <img src="/video_feed" />
          <div class="controls">
            <button class="btn-start" onclick="sendCommand('start')">Start</button>
            <button class="btn-stop" onclick="sendCommand('stop')">Stop</button>
          </div>
          <div class="status" id="status-text">STATUS: STOPPED</div>
        </div>
      </body>
    </html>
    '''

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/start', methods=['POST'])
def api_start():
    global global_is_running
    global_is_running = True
    print("[Web] User pressed START - Xe bắt đầu chạy")
    return {"status": "success", "is_running": global_is_running}

@app.route('/api/stop', methods=['POST'])
def api_stop():
    global global_is_running
    global_is_running = False
    print("[Web] User pressed STOP - Xe đã dừng")
    return {"status": "success", "is_running": global_is_running}

def run_flask_app():
    app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)
# ------------------------------------

from config.settings import (
    DEFAULT_PT_PATH, LOG_FILE_PATH, INPUT_WIDTH, INPUT_HEIGHT
)
from perception.trt_yolo import TRTYolov8
from perception.distance_estimator import DistanceEstimator, TemporalFilter
from perception.lane_detector import LaneDetector
from perception.road_follower import RoadFollower
from navigation.fsm import SmartCityFSM, FSMState
from controller.jetracer_controller import JetRacerController
from logger.telemetry import TelemetryLogger


def gstreamer_pipeline(
    sensor_id=0,
    capture_width=1280,
    capture_height=720,
    display_width=640,
    display_height=480,
    framerate=30,
    flip_method=0,
):
    """
    Tạo chuỗi cấu hình GStreamer Pipeline cho Camera CSI của NVIDIA Jetson.
    """
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        f"video/x-raw(memory:NVMM), width=(int){capture_width}, height=(int){capture_height}, framerate=(fraction){framerate}/1 ! "
        f"nvvidconv flip-method={flip_method} ! "
        f"video/x-raw, width=(int){display_width}, height=(int){display_height}, format=(string)BGRx ! "
        f"videoconvert ! video/x-raw, format=(string)BGR ! appsink"
    )


def draw_overlay(frame: np.ndarray, scene: dict, fsm: SmartCityFSM, fps: float, total_ms: float, control_str: str) -> np.ndarray:
    """
    Vẽ thông tin HUD, khung nhận diện (Bounding box), FSM state và thông số độ trễ lên màn hình.
    """
    annotated = frame.copy()

    # Vẽ các bounding box nhận diện
    for det in scene.get("raw_detections", []):
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        label = f"{det['class_name']} {det['confidence']:.2f}"
        color = (0, 255, 0)
        if "red" in det["class_name"]:
            color = (0, 0, 255)
        elif "sign" in det["class_name"]:
            color = (255, 165, 0)
        elif "stop" in det["class_name"]:
            color = (255, 255, 255)

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated, label, (x1, max(y1 - 10, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # Vẽ bảng điều khiển HUD
    hud_bg = np.zeros((100, frame.shape[1], 3), dtype=np.uint8)
    cv2.putText(hud_bg, f"FSM State: {fsm.state.name} | Decision: {fsm.current_decision.upper()}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(hud_bg, f"FPS: {fps:.1f} | Latency: {total_ms:.1f} ms | Sign: {fsm.active_sign_name}", (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.putText(hud_bg, f"Control Output: {control_str}", (10, 85),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)

    return np.vstack([hud_bg, annotated])


def main():
    parser = argparse.ArgumentParser(description="Chương trình chạy chính JetRacer Smart City Challenge 2026")
    parser.add_argument("--model", type=str, default=None, help="Đường dẫn tới file mô hình (.pt hoặc .engine). Nếu bỏ trống sẽ hiện menu chọn.")
    parser.add_argument("--road-model", type=str, default=None, help="Đường dẫn file model ResNet18 bám làn đã train. Bỏ trống để chọn.")
    parser.add_argument("--source", type=str, default="0", help="Nguồn camera: ID camera (0), đường dẫn video, hoặc 'csi'")
    parser.add_argument("--show", action="store_true", help="Hiển thị cửa sổ giao diện trực quan OpenCV")
    parser.add_argument("--web", action="store_true", help="Phát trực tiếp giao diện HUD qua Web Server ở cổng 5000")
    args = parser.parse_args()

    # --- Menu chọn mô hình tương tác ---
    if args.model is None:
        model_dir = Path("models")
        available_models = list(model_dir.glob("*.pt")) + list(model_dir.glob("*.engine"))
        
        if not available_models:
            print("[LỖI] Không tìm thấy mô hình nào trong thư mục models/!")
            sys.exit(1)
            
        print("\n=== DANH SÁCH MÔ HÌNH NHẬN DIỆN (YOLO) ===")
        for i, m_path in enumerate(available_models):
            print(f"[{i+1}] {m_path.name}")
            
        while True:
            try:
                choice = int(input(f"👉 Vui lòng chọn mô hình (1-{len(available_models)}): "))
                if 1 <= choice <= len(available_models):
                    args.model = str(available_models[choice-1])
                    print(f"Đã chọn: {args.model}\n")
                    break
                else:
                    print("Lựa chọn không hợp lệ!")
            except ValueError:
                print("Vui lòng nhập một con số.")
    # ------------------------------------

    # --- Menu chọn mô hình bám làn tương tác ---
    if args.road_model is None:
        model_dir = Path("../jetracer_lane_following/models")
        available_road_models = list(model_dir.glob("*.pth")) + list(model_dir.glob("*.onnx"))
        
        print("\n=== DANH SÁCH MÔ HÌNH BÁM LÀN (LANE FOLLOWING) ===")
        for i, m_path in enumerate(available_road_models):
            print(f"[{i+1}] {m_path.name}")
            
        while True:
            try:
                choice = int(input(f"👉 Vui lòng chọn mô hình (1-{len(available_road_models)}): "))
                if 1 <= choice <= len(available_road_models):
                    args.road_model = str(available_road_models[choice-1])
                    print(f"Đã chọn: {args.road_model}\n")
                    break
                else:
                    print("Lựa chọn không hợp lệ!")
            except ValueError:
                print("Vui lòng nhập một con số.")
    # ------------------------------------

    print("=========================================================")
    print(" BẮT ĐẦU VÒNG LẶP TỰ HÀNH JETRACER SMART CITY ")
    print("=========================================================")

    # 1. Khởi tạo Nguồn Video/Camera
    if args.source == "csi":
        cap = cv2.VideoCapture(gstreamer_pipeline(), cv2.CAP_GSTREAMER)
    elif args.source.isdigit():
        cap = cv2.VideoCapture(int(args.source))
    else:
        cap = cv2.VideoCapture(args.source)

    if not cap.isOpened():
        print(f"[CẢNH BÁO] Không thể mở nguồn camera: {args.source}. Khởi chạy luồng giả lập...")
        cap = None

    # 2. Khởi tạo các Thành phần Kiến trúc
    perception = TRTYolov8(engine_path=args.model)
    road_follower = RoadFollower(model_path=args.road_model)
    lane_detector = LaneDetector()
    temporal_filter = TemporalFilter()
    distance_estimator = DistanceEstimator()
    fsm = SmartCityFSM()
    controller = JetRacerController()
    logger = TelemetryLogger(log_path=LOG_FILE_PATH)

    if args.web:
        print("[Main] Khởi động Web Server tại cổng 5000...")
        web_thread = threading.Thread(target=run_flask_app, daemon=True)
        web_thread.start()

    print("[Main] Đã khởi tạo thành công các module. Bắt đầu vòng lặp tự hành...\n")

    frame_counter = 0

    try:
        while True:
            t_start = time.perf_counter()

            # 1. Thu nhận khung hình
            if cap is not None:
                ret, frame = cap.read()
                if not ret:
                    print("[Main] Kết thúc luồng video hoặc lỗi đọc khung hình.")
                    break
            else:
                # Tạo khung hình giả lập nếu không có camera
                frame = np.full((480, 640, 3), (80, 80, 80), dtype=np.uint8)
                cv2.line(frame, (100, 480), (280, 200), (255, 255, 255), 8)
                cv2.line(frame, (540, 480), (360, 200), (255, 255, 255), 8)

            # 2. Tính toán góc bám làn: Ưu tiên dùng Mô hình ResNet18 bám làn đã train (nếu có), nếu chưa thì dùng OpenCV Lane Detector
            if road_follower.model is not None:
                raw_lane_steering = road_follower.predict(frame)
            else:
                raw_lane_error, _ = lane_detector.process(frame)
                raw_lane_steering = controller.pid.compute(raw_lane_error)

            # 3. Suy luận AI nhận diện biển báo/đèn (TRT YOLOv8)
            det_result = perception.infer(frame)
            raw_detections = det_result["detections"]

            # 4. Lọc nhiễu & Phân tích ngữ cảnh
            filtered_dets = temporal_filter.update(raw_detections)
            scene = distance_estimator.analyze_scene(filtered_dets)

            # 5. Điều hướng Máy Trạng Thái FSM (Kết hợp góc bám làn + Quyết định rẽ giao lộ)
            steering, throttle, decision, event = fsm.update(scene, raw_lane_steering)

            # --- Kiểm tra trạng thái Start/Stop từ Web ---
            if args.web:
                global global_is_running
                if not global_is_running:
                    steering = 0.0
                    throttle = 0.0
                    decision = "STOPPED (WEB UI)"

            # 6. Gửi lệnh điều khiển phần cứng (PCA9685)
            controller.set_control(steering, throttle)

            # 7. Tính toán Độ trễ & Đo đạc Telemetry
            t_end = time.perf_counter()
            total_latency_ms = (t_end - t_start) * 1000.0
            fps = 1000.0 / max(total_latency_ms, 1e-3)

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

            frame_counter += 1
            if frame_counter % 30 == 0:
                detected_classes = [det['class_name'] for det in raw_detections] if raw_detections else ["none"]
                print(f"[Loop] FPS: {fps:.1f} | Latency: {total_latency_ms:.1f} ms | State: {fsm.state.name} | Event: {event} | Detections: {detected_classes}")

            # 8. Hiển thị Giao diện trực quan
            if args.show or args.web:
                visual_frame = draw_overlay(frame, scene, fsm, fps, total_latency_ms, control_str)
                
                if args.web:
                    global global_visual_frame
                    global_visual_frame = visual_frame.copy()

                if args.show:
                    cv2.imshow("JetRacer Smart City Challenge", visual_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        print("[Main] Người dùng dừng chương trình.")
                        break

            # Điều kiện thoát khi về tới đích
            if fsm.state == FSMState.ARRIVED_GOAL:
                print("[Main] ĐÃ VỀ ĐÍCH! Dừng xe hoàn toàn.")
                break

    except KeyboardInterrupt:
        print("[Main] Đã dừng chương trình bởi KeyboardInterrupt.")

    finally:
        # Giải phóng tài nguyên
        controller.stop()
        logger.close()
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        print("[Main] Đã đóng chương trình an toàn.")


if __name__ == "__main__":
    main()
