# -*- coding: utf-8 -*-
"""
FILE CHÍNH ĐIỀU KHIỂN XE JETRACER THI ĐẤU BÁM ĐƯỜNG (LANE FOLLOWING MAIN LOOP)
Tích hợp: PyTorch/TensorRT + PID Controller + Dynamic Throttle + Live Web Streamer + Safety Shutdown
"""

import sys
import time
import signal
import threading
import json
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn
import torch
import cv2
import numpy as np

import config
from utils.camera import CSICameraHandler
from utils.preprocess import ImagePreprocessor
from utils.pid import PIDController
from utils.trt_helper import load_pytorch_model, load_tensorrt_model
from utils.car_handler import SmartJetRacer

global_follower = None

# Khung ảnh vẽ thông số AI trực quan để phát luồng Web
latest_web_frame = None
latest_telemetry = {"fps": 0.0, "steering": 0.0, "throttle": 0.0, "target_x": 0.0}

HTML_LIVE_PAGE = """<!DOCTYPE html>
<html>
<head>
    <title>JetRacer Autonomous Live Telemetry</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
        body { font-family: Arial, sans-serif; text-align: center; background: #121212; color: #fff; margin: 0; padding: 20px; }
        h1 { color: #00e676; margin-bottom: 5px; }
        .card { background: #1e1e1e; padding: 20px; border-radius: 12px; max-width: 600px; margin: auto; box-shadow: 0 4px 10px rgba(0,0,0,0.5); }
        img { width: 100%; max-width: 480px; height: auto; border-radius: 8px; border: 2px solid #00e676; display: block; margin: 10px auto; }
        .telemetry { display: flex; justify-content: space-around; background: #263238; padding: 12px; border-radius: 8px; font-weight: bold; margin-top: 10px; }
        .stat { color: #00e676; }
        .val { color: #ffd54f; }
        .controls { background: #263238; padding: 15px; border-radius: 8px; margin-top: 15px; text-align: left;}
        .controls h3 { color: #00e676; margin-top: 0; text-align: center; font-size: 1.1em;}
        .control-group { margin-bottom: 15px; }
        .control-group label { display: inline-block; width: 140px; font-weight: bold; color: #b0bec5;}
        .control-group input[type=range] { width: calc(100% - 210px); vertical-align: middle; }
        .control-group span { display: inline-block; width: 50px; text-align: right; font-weight: bold; color: #ffd54f;}
        .btn-start { background: #66bb6a; color: #000; padding: 12px; border: none; border-radius: 8px; font-weight: bold; font-size: 16px; cursor: pointer; width: 45%; margin-right: 5%; box-shadow: 0 4px 6px rgba(0,0,0,0.3);}
        .btn-stop { background: #ef5350; color: #fff; padding: 12px; border: none; border-radius: 8px; font-weight: bold; font-size: 16px; cursor: pointer; width: 45%; box-shadow: 0 4px 6px rgba(0,0,0,0.3);}
        .btn-start:hover, .btn-stop:hover { opacity: 0.8; transform: scale(1.02); }
    </style>
</head>
<body>
    <div class="card">
        <h1>🏎️ JetRacer Stream</h1>
        <img src="/video_feed" alt="Autonomous Camera Stream">
        <div class="telemetry">
            <div>Góc Lái: <span class="val" id="st">0.00</span></div>
            <div>Mức Ga: <span class="val" id="th">0.00</span></div>
            <div>Tâm: <span class="val" id="tx">0.00</span></div>
        </div>
        <div class="controls">
            <div style="text-align: center; margin-bottom: 20px;">
                <button class="btn-start" onclick="sendCommand('start')">▶️ START (CHẠY)</button>
                <button class="btn-stop" onclick="sendCommand('stop')">⏹️ STOP (DỪNG)</button>
            </div>
            <h3>⚙️ Live Tuning Panel</h3>
            <div class="control-group">
                <label>Steering Gain:</label>
                <input type="range" id="sl-steering" min="-2.0" max="2.0" step="0.05" value="-0.9" oninput="updateVal('sl-steering', 'val-steering'); sendUpdate()">
                <span id="val-steering">-0.90</span>
            </div>
            <div class="control-group">
                <label>Max Throttle:</label>
                <input type="range" id="sl-throttle" min="0.0" max="2.0" step="0.05" value="1.2" oninput="updateVal('sl-throttle', 'val-throttle'); sendUpdate()">
                <span id="val-throttle">1.20</span>
            </div>
            <div class="control-group">
                <label>PID Kp:</label>
                <input type="range" id="sl-kp" min="0.0" max="5.0" step="0.1" value="2.5" oninput="updateVal('sl-kp', 'val-kp'); sendUpdate()">
                <span id="val-kp">2.50</span>
            </div>
            <div class="control-group">
                <label>PID Kd:</label>
                <input type="range" id="sl-kd" min="0.0" max="2.0" step="0.05" value="0.5" oninput="updateVal('sl-kd', 'val-kd'); sendUpdate()">
                <span id="val-kd">0.50</span>
            </div>
        </div>
    </div>
    <script>
        function sendCommand(cmd) {
            fetch('/' + cmd, { method: 'POST' }).then(r => console.log('Command sent: ' + cmd));
        }
        function updateVal(sliderId, textId) {
            let val = parseFloat(document.getElementById(sliderId).value).toFixed(2);
            document.getElementById(textId).innerText = val;
        }
        let debounceTimer;
        function sendUpdate() {
            clearTimeout(debounceTimer);
            debounceTimer = setTimeout(() => {
                const data = {
                    steering_gain: parseFloat(document.getElementById('sl-steering').value),
                    max_throttle: parseFloat(document.getElementById('sl-throttle').value),
                    kp: parseFloat(document.getElementById('sl-kp').value),
                    kd: parseFloat(document.getElementById('sl-kd').value)
                };
                fetch('/update_config', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(data)
                }).then(res => console.log('Config updated!'));
            }, 200);
        }
        fetch('/get_config').then(r => r.json()).then(data => {
            if(data.steering_gain !== undefined) {
                document.getElementById('sl-steering').value = data.steering_gain;
                updateVal('sl-steering', 'val-steering');
            }
            if(data.max_throttle !== undefined) {
                document.getElementById('sl-throttle').value = data.max_throttle;
                updateVal('sl-throttle', 'val-throttle');
            }
            if(data.kp !== undefined) {
                document.getElementById('sl-kp').value = data.kp;
                updateVal('sl-kp', 'val-kp');
            }
            if(data.kd !== undefined) {
                document.getElementById('sl-kd').value = data.kd;
                updateVal('sl-kd', 'val-kd');
            }
        }).catch(e => console.log(e));
    </script>
</body>
</html>
"""

class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    pass

class LiveStreamHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        global latest_web_frame
        if self.path == '/':
            self.send_response(200)
            self.send_header('Content-type', 'text/html; charset=utf-8')
            self.end_headers()
            self.wfile.write(HTML_LIVE_PAGE.encode('utf-8'))
        elif self.path == '/get_config':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            data = {
                "steering_gain": config.JETRACER_CONFIG.get("steering_gain", -0.9),
                "max_throttle": config.THROTTLE_CONFIG.get("max_throttle", 1.2),
                "kp": config.PID_CONFIG.get("Kp", 2.5),
                "kd": config.PID_CONFIG.get("Kd", 0.5)
            }
            self.wfile.write(json.dumps(data).encode('utf-8'))
        elif self.path == '/video_feed':
            self.send_response(200)
            self.send_header('Content-type', 'multipart/x-mixed-replace; boundary=frame')
            self.end_headers()
            while True:
                if latest_web_frame is not None:
                    ret, jpeg = cv2.imencode('.jpg', latest_web_frame)
                    if ret:
                        self.wfile.write(b'--frame\r\n')
                        self.send_header('Content-type', 'image/jpeg')
                        self.send_header('Content-length', str(len(jpeg)))
                        self.end_headers()
                        self.wfile.write(jpeg.tobytes())
                        self.wfile.write(b'\r\n')
                time.sleep(0.04)

    def do_POST(self):
        global global_follower
        
        if self.path == '/start':
            if global_follower: global_follower.is_driving = True
            print("\n[WEB COMMAND] 🚀 Lệnh START từ Web: Xe bắt đầu chạy!")
            self.send_response(200)
            self.end_headers()
            return
            
        if self.path == '/stop':
            if global_follower: global_follower.is_driving = False
            if global_follower and global_follower.car: global_follower.car.stop()
            print("\n[WEB COMMAND] 🛑 Lệnh STOP từ Web: Xe đã dừng an toàn.")
            self.send_response(200)
            self.end_headers()
            return

        if self.path == '/update_config':
            content_length = int(self.headers.get('Content-Length', 0))
            if content_length > 0:
                post_data = self.rfile.read(content_length)
                try:
                    data = json.loads(post_data.decode('utf-8'))
                    if "steering_gain" in data:
                        config.JETRACER_CONFIG["steering_gain"] = data["steering_gain"]
                        if global_follower and global_follower.car:
                            global_follower.car.steering_gain = data["steering_gain"]
                    if "max_throttle" in data:
                        config.THROTTLE_CONFIG["max_throttle"] = data["max_throttle"]
                    if "kp" in data:
                        config.PID_CONFIG["Kp"] = data["kp"]
                        if global_follower and global_follower.pid:
                            global_follower.pid.Kp = data["kp"]
                    if "kd" in data:
                        config.PID_CONFIG["Kd"] = data["kd"]
                        if global_follower and global_follower.pid:
                            global_follower.pid.Kd = data["kd"]
                    print(f"\n[WEB TUNING] Đã cập nhật cấu hình qua Web: {data}")
                    self.send_response(200)
                    self.send_header('Content-type', 'application/json')
                    self.end_headers()
                    self.wfile.write(json.dumps({"status": "success"}).encode('utf-8'))
                except Exception as e:
                    print(f"\n[WEB TUNING ERROR] {e}")
                    self.send_response(400)
                    self.end_headers()
            else:
                self.send_response(400)
                self.end_headers()

    def log_message(self, format, *args):
        return

def start_web_server():
    try:
        server = ThreadedHTTPServer(('0.0.0.0', 5002), LiveStreamHandler)
        print("==================================================")
        print(" 📸 ĐÃ MỞ LIVESTREAM CAMERA AI TRỰC TIẾP (PORT 5002)")
        print(" Mở trình duyệt xem xe chạy: http://<IP_XE>:5002  ")
        print("==================================================")
        server.serve_forever()
    except Exception:
        pass

def select_model_interactive():
    return config.select_model_interactive()

class JetRacerLaneFollower:
    """
    Lớp chính quản lý xe JetRacer thi đấu bám đường sa bàn.
    """
    def __init__(self, model_config=None):
        self.model_config = model_config if model_config is not None else config.MODEL_CONFIG

        print("==================================================")
        print("   KHIỂN XE JETRACER BÁM ĐƯỜNG - THI ĐẤU SA BÀN  ")
        print("==================================================")
        print("\n--- THÔNG SỐ CẤU HÌNH HIỆN TẠI (config.py) ---")
        print("JETRACER_CONFIG =", config.JETRACER_CONFIG)
        print("PID_CONFIG      =", config.PID_CONFIG)
        print("THROTTLE_CONFIG =", config.THROTTLE_CONFIG)
        print("----------------------------------------------\n")

        # 1. Khởi tạo xe JetRacer (NvidiaRacecar)
        self.car = None
        self._init_car()

        # 2. Load Mô hình AI (TensorRT hoặc PyTorch) TRƯỚC TIÊN
        # Đưa lên trước Camera để quá trình convert TensorRT (mất 2 phút) không làm crash Camera
        self.model = None
        self.use_trt = False
        self._init_model()

        # 3. Khởi tạo Camera CSI
        cam_cfg = config.CAMERA_CONFIG
        self.camera = CSICameraHandler(
            width=cam_cfg["width"],
            height=cam_cfg["height"],
            capture_width=cam_cfg["capture_width"],
            capture_height=cam_cfg["capture_height"],
            capture_fps=cam_cfg["capture_fps"],
            flip_method=cam_cfg["flip_method"]
        )

        # 4. Khởi tạo Tiền xử lý ảnh (Preprocessor)
        prep_cfg = config.PREPROCESS_CONFIG
        self.preprocessor = ImagePreprocessor(
            crop_top_ratio=prep_cfg["crop_top_ratio"],
            input_size=prep_cfg["input_size"],
            mean=prep_cfg["mean"],
            std=prep_cfg["std"]
        )

        # 5. Khởi tạo Bộ điều khiển PID
        pid_cfg = config.PID_CONFIG
        self.pid = PIDController(
            Kp=pid_cfg["Kp"],
            Ki=pid_cfg["Ki"],
            Kd=pid_cfg["Kd"],
            output_limits=pid_cfg["output_limits"]
        )

        # Khởi chạy Web Server phát livestream camera cổng 5002
        threading.Thread(target=start_web_server, daemon=True).start()

        # Biến trạng thái hoạt động
        self.is_running = False
        self.is_driving = False  # Kiểm soát xe chạy/dừng từ Web (Start/Stop)

    def _init_car(self):
        j_cfg = config.JETRACER_CONFIG
        self.car = SmartJetRacer(
            steering_gain=j_cfg["steering_gain"],
            steering_offset=j_cfg["steering_offset"],
            throttle_gain=j_cfg["throttle_gain"]
        )

    def _init_model(self):
        m_cfg = self.model_config
        preset_name = m_cfg.get("name", "Custom Model")
        idx = m_cfg.get("index", 1)
        print(f"[INFO] 🤖 Đang nạp Mô hình AI [Preset {idx}]: {preset_name}...")
        pth_model = load_pytorch_model(m_cfg["pth_path"], backbone=m_cfg["backbone"])

        if m_cfg["use_tensorrt"]:
            self.model = load_tensorrt_model(m_cfg["trt_path"], pth_model_fallback=pth_model)
            if self.model is not None:
                self.use_trt = True
                print(f"[SUCCESS] Đã nạp thành công Mô hình TensorRT cho [{preset_name}] tối ưu tốc độ (30-60+ FPS)!")
                return

        self.model = pth_model
        self.use_trt = False
        print("[WARNING] Đang sử dụng mô hình PyTorch chuẩn (tốc độ ~13 FPS).")

    def calculate_dynamic_throttle(self, steering_angle, error_x):
        t_cfg = config.THROTTLE_CONFIG
        max_t = t_cfg["max_throttle"]
        min_t = t_cfg["min_throttle"]
        sharp_turn_threshold = t_cfg["sharp_turn_threshold"]

        abs_steering = abs(steering_angle)
        abs_error = abs(error_x)

        turn_severity = max(abs_steering, abs_error / sharp_turn_threshold)
        turn_severity = min(1.0, turn_severity)

        throttle = max_t - turn_severity * (max_t - min_t)
        return float(throttle)

    def set_actuators(self, steering, throttle):
        if self.car is not None:
            self.car.set_steering(steering)
            self.car.set_throttle(throttle)

    def emergency_stop(self):
        print("\n[SAFETY] KÍCH HOẠT DỪNG XE AN TOÀN!")
        if self.car is not None:
            self.car.stop()
        if self.camera:
            self.camera.release()

    def run(self):
        global latest_web_frame
        self.is_running = True
        fps_counter = 0
        
        start_time = time.time()
        
        print("\n[READY] Đã nạp xong toàn bộ hệ thống! Camera đang stream lên Web.")
        print("💡 TIP: Mở giao diện Web (http://<IP_XE>:5002) bấm nút [▶️ START] để cho xe chạy, bấm [⏹️ STOP] để dừng.")
        print("\n[START] Bắt đầu vòng lặp điều khiển xe tự hành. Nhấn Ctrl+C trên terminal để thoát hoàn toàn.")
        
        try:
            while self.is_running:
                # 1. Đọc ảnh từ Camera CSI
                frame = self.camera.read()
                if frame is None:
                    time.sleep(0.005)
                    continue

                # 2. Tiền xử lý ảnh (Crop ROI, Resize, Normalize Tensor)
                tensor_input = self.preprocessor.preprocess(frame)
                if tensor_input is None:
                    continue

                # 3. Dự đoán tọa độ tâm đường (x, y) từ Mô hình AI
                with torch.no_grad():
                    outputs = self.model(tensor_input)
                    prediction = outputs.cpu().numpy()[0]
                    target_x = float(prediction[0])
                    target_y = float(prediction[1])

                # 4. Tính toán góc lái theo PID dựa trên độ lệch target_x
                steering_angle = self.pid.update(error=target_x)

                # 5. Tính toán tốc độ ga linh hoạt (Dynamic Throttle)
                throttle = self.calculate_dynamic_throttle(steering_angle, error_x=target_x)

                # 6. Gửi tín hiệu xuống động cơ & servo xe
                if self.is_driving:
                    self.set_actuators(steering=steering_angle, throttle=throttle)
                else:
                    self.set_actuators(steering=0.0, throttle=0.0) # Đang Stop thì không chạy động cơ

                # 7. Vẽ trực quan điểm tâm AI dự đoán (Red Dot) & Tia định hướng lên ảnh phát Web
                annotated_frame = frame.copy()
                h, w = annotated_frame.shape[:2]
                
                # Chuyển x, y từ dải [-1.0, 1.0] sang tọa độ pixel ảnh
                px = int((target_x / 2.0 + 0.5) * w)
                py = int((target_y / 2.0 + 0.5) * h)
                
                # Vẽ trục tâm xe (vạch đứt trắng) và điểm target (chấm đỏ)
                cv2.line(annotated_frame, (w // 2, h), (px, py), (0, 0, 255), 2)
                cv2.circle(annotated_frame, (px, py), 6, (0, 255, 0), -1)
                
                # Cập nhật ảnh phát web 5002
                latest_web_frame = annotated_frame

                # Hiển thị FPS + Thông số Telemetry
                fps_counter += 1
                if time.time() - start_time >= 1.0:
                    fps = fps_counter / (time.time() - start_time)
                    print(f"[STATUS] FPS: {fps:.1f} | Steering: {steering_angle:+.2f} | Throttle: {throttle:.2f} | Target X: {target_x:+.2f}")
                    fps_counter = 0
                    start_time = time.time()

        except KeyboardInterrupt:
            print("\n[INFO] Người dùng nhấn Ctrl+C ngắt lệnh.")
        except Exception as e:
            print(f"\n[ERROR] Phát hiện lỗi trong vòng lặp chính: {e}")
        finally:
            self.emergency_stop()

if __name__ == "__main__":
    selected_model_cfg = select_model_interactive()
    follower = JetRacerLaneFollower(model_config=selected_model_cfg)
    
    global_follower = follower
    
    def signal_handler(sig, frame):
        follower.is_running = False
        follower.emergency_stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    follower.run()


