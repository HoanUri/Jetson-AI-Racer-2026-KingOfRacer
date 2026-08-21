# -*- coding: utf-8 -*-
"""
CÔNG CỤ 3: TRÌNH GIẢ LẬP XE CHẠY ẢO PHÁT WEB LIVESTREAM (VIRTUAL DRIVER SIMULATOR)
Đọc liên tục ảnh từ tập dữ liệu sa bàn, chạy qua Mô hình AI & PID Controller thời gian thực
và phát luồng video MJPEG + Telemetry lên trình duyệt web tại địa chỉ: http://localhost:5002
"""

import os
import sys
import glob
import time
import signal
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn
import cv2
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import config
from utils.pid import PIDController
from utils.trt_helper import load_pytorch_model

# Khung ảnh Web Stream & Telemetry toàn cục
latest_web_frame = None
latest_stats = {"fps": 0.0, "steering": 0.0, "throttle": 1.0, "target_x": 0.0, "img_name": ""}

HTML_SIM_PAGE = """<!DOCTYPE html>
<html>
<head>
    <title>JetRacer Virtual Driver Simulator</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
        body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; text-align: center; background: #0f172a; color: #f8fafc; margin: 0; padding: 20px; }
        h1 { color: #38bdf8; margin-bottom: 5px; font-size: 24px; }
        .subtitle { color: #94a3b8; font-size: 14px; margin-bottom: 20px; }
        .card { background: #1e293b; padding: 20px; border-radius: 16px; max-width: 600px; margin: auto; box-shadow: 0 10px 25px rgba(0,0,0,0.5); border: 1px solid #334155; }
        .stream-box { position: relative; display: inline-block; width: 100%; max-width: 520px; border-radius: 12px; overflow: hidden; border: 2px solid #38bdf8; }
        img { width: 100%; height: auto; display: block; }
        .telemetry { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; background: #0f172a; padding: 15px; border-radius: 12px; font-weight: bold; margin-top: 15px; border: 1px solid #334155; }
        .stat-label { font-size: 12px; color: #94a3b8; text-transform: uppercase; letter-spacing: 1px; }
        .stat-val { font-size: 20px; color: #38bdf8; margin-top: 4px; font-family: monospace; }
        .highlight { color: #4ade80; }
        .warning { color: #facc15; }
    </style>
</head>
<body>
    <div class="card">
        <h1>🏎️ JetRacer Virtual Driver Web Simulator</h1>
        <p class="subtitle">Giả Lập Xe Chạy Tự Hành & Dự Đoán AI Thời Gian Thực</p>
        <div class="stream-box">
            <img src="/video_feed" alt="Virtual JetRacer Stream">
        </div>
        <div class="telemetry">
            <div><div class="stat-label">Tốc độ (FPS)</div><div class="stat-val highlight" id="fps">30.0</div></div>
            <div><div class="stat-label">Góc Lái (Steering)</div><div class="stat-val" id="st">0.00</div></div>
            <div><div class="stat-label">Mức Ga (Throttle)</div><div class="stat-val warning" id="th">1.00</div></div>
        </div>
    </div>
</body>
</html>
"""

class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True

class SimStreamHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        global latest_web_frame
        if self.path == '/':
            self.send_response(200)
            self.send_header('Content-type', 'text/html; charset=utf-8')
            self.end_headers()
            self.wfile.write(HTML_SIM_PAGE.encode('utf-8'))
        elif self.path == '/video_feed':
            self.send_response(200)
            self.send_header('Content-type', 'multipart/x-mixed-replace; boundary=frame')
            self.end_headers()
            while True:
                if latest_web_frame is not None:
                    ret, jpeg = cv2.imencode('.jpg', latest_web_frame)
                    if ret:
                        try:
                            self.wfile.write(b'--frame\r\n')
                            self.send_header('Content-type', 'image/jpeg')
                            self.send_header('Content-length', str(len(jpeg)))
                            self.end_headers()
                            self.wfile.write(jpeg.tobytes())
                            self.wfile.write(b'\r\n')
                        except Exception:
                            break
                time.sleep(0.033)

    def log_message(self, format, *args):
        return

def start_sim_web_server():
    try:
        server = ThreadedHTTPServer(('0.0.0.0', 5002), SimStreamHandler)
        server.serve_forever()
    except Exception:
        pass

def run_simulation():
    global latest_web_frame, latest_stats
    
    dataset_dir = os.path.join(BASE_DIR, "dataset")
    image_paths = sorted(glob.glob(os.path.join(dataset_dir, "*.jpg")) + glob.glob(os.path.join(dataset_dir, "*.png")))
    
    if not image_paths:
        print(f"[ERROR] Không tìm thấy ảnh trong thư mục: {dataset_dir}")
        return

    # Cho phép người dùng chọn mô hình AI muốn chạy tương tác hoặc qua CLI
    model_cfg = config.select_model_interactive()
    preset_name = model_cfg.get("name", "AI Model")
    crop_ratio = config.PREPROCESS_CONFIG.get("crop_top_ratio", 0.45)
    
    print("\n" + "=" * 65)
    print(" 🚀 BẮT ĐẦU CHẠY GIẢ LẬP XE TỰ HÀNH PHÁT STREAM WEB")
    print("=" * 65)
    print(f"🤖 Mô hình AI đang chạy: {preset_name}")
    print(f"✂️ Crop Top Ratio: {crop_ratio}")
    print(f"📂 Số lượng khung ảnh sa bàn: {len(image_paths)} frames")
    print("----------------------------------------------------------------------")
    print(" 🌐 BẤM VÀO LIÊN KẾT TRÌNH DUYỆT ĐỂ XEM XE CHẠY ÁO:")
    print(" 👉 HTTP://LOCALHOST:5002   hoặc   HTTP://127.0.0.1:5002")
    print("----------------------------------------------------------------------")
    print(" ⏹️ Nhấn Ctrl + C trên Terminal để DỪNG GIẢ LẬP.")
    print("=" * 65 + "\n")

    # Nạp mô hình PyTorch
    print(f"[INFO] Đang nạp Weights mô hình từ: {model_cfg['pth_path']}...")
    model = load_pytorch_model(model_cfg["pth_path"], backbone=model_cfg["backbone"], device="cpu")
    model.eval()

    # Khởi tạo PID Controller
    pid_cfg = config.PID_CONFIG
    pid = PIDController(Kp=pid_cfg["Kp"], Ki=pid_cfg["Ki"], Kd=pid_cfg["Kd"], output_limits=pid_cfg["output_limits"])

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.PREPROCESS_CONFIG["mean"], std=config.PREPROCESS_CONFIG["std"])
    ])

    # Khởi chạy Web Server background cổng 5002
    server_thread = threading.Thread(target=start_sim_web_server, daemon=True)
    server_thread.start()

    img_idx = 0
    total_imgs = len(image_paths)
    fps_counter = 0
    start_time = time.time()
    current_fps = 30.0

    try:
        while True:
            img_path = image_paths[img_idx]
            frame = cv2.imread(img_path)
            if frame is None:
                img_idx = (img_idx + 1) % total_imgs
                continue

            h, w = frame.shape[:2]
            top_cut = int(h * crop_ratio)

            # Tách nhãn Ground Truth từ tên file (nếu có)
            filename = os.path.basename(img_path)
            parts = filename.split("_")
            try:
                gt_x = float(parts[1])
                gt_y = float(parts[2])
                if gt_x > 1.0 or gt_x < -1.0: gt_x = (gt_x - 112.0) / 112.0
                if gt_y > 1.0 or gt_y < -1.0: gt_y = (gt_y - 112.0) / 112.0
                has_gt = True
            except Exception:
                gt_x, gt_y = 0.0, 0.0
                has_gt = False

            # Tiền xử lý & Dự đoán AI
            pil_img = Image.fromarray(cv2.cvtColor(frame[top_cut:h, 0:w], cv2.COLOR_BGR2RGB))
            tensor_input = transform(pil_img).unsqueeze(0)

            with torch.no_grad():
                outputs = model(tensor_input).numpy()[0]
                target_x = float(outputs[0])
                target_y = float(outputs[1])

            # Tính toán góc bẻ lái PID & Mức ga
            steering_angle = pid.update(error=target_x)
            throttle = config.THROTTLE_CONFIG.get("max_throttle", 1.00)

            # Vẽ giao diện Telemetry trực quan lên Khung ảnh
            annotated = frame.copy()
            
            # Vạch ROI Crop
            cv2.line(annotated, (0, top_cut), (w, top_cut), (255, 255, 0), 1)

            # 🟢 Ground Truth (nếu có)
            if has_gt:
                gt_px = int((gt_x / 2.0 + 0.5) * w)
                gt_py = int((gt_y / 2.0 + 0.5) * h)
                cv2.circle(annotated, (gt_px, gt_py), 5, (0, 255, 0), -1)

            # 🔴 AI Target Point & Tia bẻ lái
            pred_px = int((target_x / 2.0 + 0.5) * w)
            pred_py = int((target_y / 2.0 + 0.5) * h)
            cv2.line(annotated, (w // 2, h), (pred_px, pred_py), (0, 0, 255), 2)
            cv2.circle(annotated, (pred_px, pred_py), 6, (0, 0, 255), -1)

            # Bảng HUD Overlay phía trên
            cv2.rectangle(annotated, (0, 0), (w, 45), (15, 23, 42), -1)
            cv2.putText(annotated, f"Model [{model_cfg.get('index', 1)}]: {preset_name[:24]}", 
                        (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 213, 79), 1)
            cv2.putText(annotated, f"FPS: {current_fps:.1f} | Steer: {steering_angle:+.2f} | Throttle: {throttle:.2f}", 
                        (10, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (56, 189, 248), 1)

            latest_web_frame = annotated

            fps_counter += 1
            if time.time() - start_time >= 1.0:
                current_fps = fps_counter / (time.time() - start_time)
                fps_counter = 0
                start_time = time.time()
                print(f"[SIMULATOR RUNNING] Frame [{img_idx+1}/{total_imgs}] | FPS: {current_fps:.1f} | Steering: {steering_angle:+.2f} | Throttle: {throttle:.2f}")

            img_idx = (img_idx + 1) % total_imgs
            time.sleep(0.033) # Giữ nhịp 30 FPS mượt mà

    except KeyboardInterrupt:
        print("\n[INFO] Đã ngắt trình giả lập xe tự hành. Dừng phát Web.")

if __name__ == "__main__":
    run_simulation()
