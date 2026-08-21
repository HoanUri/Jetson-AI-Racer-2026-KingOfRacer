# -*- coding: utf-8 -*-
"""
Web App Thu Thập Dữ Liệu & Gán Nhãn Tự Động Cho JetRacer Lane Following.
Hỗ trợ đường gióng tâm xe (Center Line) + Tia định hướng (Vector Trajectory) trực quan.
"""

import os
import time
import uuid
import cv2
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn
from utils.camera import CSICameraHandler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
os.makedirs(DATASET_DIR, exist_ok=True)

# Khởi tạo camera (Chuẩn FPS=60 cho cảm biến IMX219)
camera = CSICameraHandler(width=224, height=224, capture_width=1280, capture_height=720, capture_fps=60)

HTML_PAGE = """<!DOCTYPE html>
<html>
<head>
    <title>Thu Thập Dữ Liệu Sa Bàn - JetRacer</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
        body { font-family: Arial, sans-serif; text-align: center; background: #121212; color: #fff; margin: 0; padding: 20px; }
        h1 { color: #00e676; margin-bottom: 5px; }
        p { color: #aaa; font-size: 14px; }
        .card { background: #1e1e1e; padding: 20px; border-radius: 12px; max-width: 540px; margin: auto; box-shadow: 0 4px 10px rgba(0,0,0,0.5); }
        .img-container { position: relative; display: inline-block; cursor: crosshair; margin-top: 10px; user-select: none; }
        img { width: 100%; max-width: 448px; height: auto; border-radius: 8px; border: 2px solid #00e676; display: block; }
        
        /* Trục gióng tâm xe */
        .center-axis { position: absolute; left: 50%; top: 0; bottom: 0; border-left: 2px dashed rgba(255,255,255,0.4); pointer-events: none; }
        
        /* Tia vector hướng lái */
        svg { position: absolute; top: 0; left: 0; width: 100%; height: 100%; pointer-events: none; }
        
        .counter { font-size: 18px; font-weight: bold; color: #00e676; margin-top: 15px; }
        .coord-display { font-size: 16px; font-weight: bold; color: #ffd54f; margin-top: 5px; }
        .hint { background: #263238; padding: 10px; border-radius: 6px; font-size: 13px; color: #80d8ff; margin-top: 15px; text-align: left; }
    </style>
</head>
<body>
    <div class="card">
        <h1>📸 Thu Thập Dữ Liệu Sa Bàn</h1>
        <p>Bấm chuột vào <b>TÂM ĐƯỜNG PHÍA TRƯỚC XE</b> để định hướng bẻ lái</p>
        
        <div class="img-container" onclick="savePoint(event, this)">
            <img id="stream" src="/video_feed" alt="Camera Stream">
            <!-- Đường gióng trung tâm xe -->
            <div class="center-axis"></div>
            
            <!-- Vẽ tia định hướng từ đầu xe đến vị trí click -->
            <svg id="svgOverlay">
                <line id="vectorLine" x1="50%" y1="100%" x2="50%" y2="50%" stroke="#ff1744" stroke-width="3" stroke-dasharray="4" style="display:none;" />
                <circle id="targetDot" cx="50%" cy="50%" r="7" fill="#ff1744" stroke="#ffffff" stroke-width="2" style="display:none;" />
            </svg>
        </div>

        <div class="coord-display" id="coords">Tọa độ bẻ lái: X = 0.00 (Đi Thẳng)</div>
        <div class="counter" id="count">📁 Tổng số ảnh đã thu thập: 0 ảnh</div>
        
        <div class="hint">
            🎯 <b>Hướng dẫn đường gióng:</b><br>
            • <b>Vạch nét đứt trắng:</b> Là trục chính giữa của xe.<br>
            • <b>Đường màu đỏ:</b> Là tia hướng bẻ lái xe sẽ di chuyển theo.<br>
            • Bấm sát <b>trục giữa</b> khi đường thẳng, bấm lệch <b>trái/phải</b> khi xe vào góc cua!
        </div>
    </div>

    <script>
        function updateCount() {
            fetch('/count').then(r => r.text()).then(c => {
                document.getElementById('count').innerText = "📁 Tổng số ảnh đã thu thập: " + c + " ảnh";
            });
        }
        setInterval(updateCount, 2500);
        updateCount();

        function savePoint(event, container) {
            var rect = container.getBoundingClientRect();
            var x_pixel = event.clientX - rect.left;
            var y_pixel = event.clientY - rect.top;
            
            var width = rect.width;
            var height = rect.height;

            // Chuẩn hóa x, y về dải [-1.0, 1.0]
            var norm_x = ((x_pixel / width) - 0.5) * 2.0;
            var norm_y = ((y_pixel / height) - 0.5) * 2.0;

            // Cập nhật Tia Vector đỏ trực quan
            var line = document.getElementById('vectorLine');
            var dot = document.getElementById('targetDot');
            
            line.setAttribute('x1', (width / 2) + 'px');
            line.setAttribute('y1', height + 'px');
            line.setAttribute('x2', x_pixel + 'px');
            line.setAttribute('y2', y_pixel + 'px');
            line.style.display = 'block';

            dot.setAttribute('cx', x_pixel + 'px');
            dot.setAttribute('cy', y_pixel + 'px');
            dot.style.display = 'block';

            // Mô tả hướng lái
            var direction = "Đi Thẳng";
            if (norm_x < -0.15) direction = "Cua Trái";
            else if (norm_x > 0.15) direction = "Cua Phải";
            
            document.getElementById('coords').innerText = "Tọa độ bẻ lái: X = " + norm_x.toFixed(2) + " (" + direction + ")";

            // Gửi dữ liệu lưu ảnh
            fetch('/save?x=' + norm_x.toFixed(4) + '&y=' + norm_y.toFixed(4))
                .then(r => r.text())
                .then(count => {
                    document.getElementById('count').innerText = "📁 Tổng số ảnh đã thu thập: " + count + " ảnh";
                });
        }
    </script>
</body>
</html>
"""

class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    pass

class DataCollectHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/':
            self.send_response(200)
            self.send_header('Content-type', 'text/html; charset=utf-8')
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode('utf-8'))
        elif self.path == '/video_feed':
            self.send_response(200)
            self.send_header('Content-type', 'multipart/x-mixed-replace; boundary=frame')
            self.end_headers()
            while True:
                frame = camera.read()
                if frame is None:
                    time.sleep(0.05)
                    continue
                ret, jpeg = cv2.imencode('.jpg', frame)
                if not ret:
                    continue
                self.wfile.write(b'--frame\r\n')
                self.send_header('Content-type', 'image/jpeg')
                self.send_header('Content-length', str(len(jpeg)))
                self.end_headers()
                self.wfile.write(jpeg.tobytes())
                self.wfile.write(b'\r\n')
                time.sleep(0.05)
        elif self.path.startswith('/save'):
            from urllib.parse import parse_qs, urlparse
            query = parse_qs(urlparse(self.path).query)
            x = query.get('x', ['0.0'])[0]
            y = query.get('y', ['0.0'])[0]

            frame = camera.read()
            if frame is not None:
                img_id = str(uuid.uuid4())[:8]
                filename = f"xy_{x}_{y}_{img_id}.jpg"
                filepath = os.path.join(DATASET_DIR, filename)
                cv2.imwrite(filepath, frame)

            files_count = len([f for f in os.listdir(DATASET_DIR) if f.endswith(('.jpg', '.png'))])
            self.send_response(200)
            self.send_header('Content-type', 'text/plain')
            self.end_headers()
            self.wfile.write(str(files_count).encode('utf-8'))

        elif self.path == '/count':
            files_count = len([f for f in os.listdir(DATASET_DIR) if f.endswith(('.jpg', '.png'))])
            self.send_response(200)
            self.send_header('Content-type', 'text/plain')
            self.end_headers()
            self.wfile.write(str(files_count).encode('utf-8'))

    def log_message(self, format, *args):
        return

if __name__ == '__main__':
    server = ThreadedHTTPServer(('0.0.0.0', 5001), DataCollectHandler)
    print("==================================================")
    print(" 📸 ĐÃ MỞ SERVER THU THẬP DỮ LIỆU SA BÀN JETRACER ")
    print(" Mở trình duyệt truy cập: http://172.20.10.2:5001 ")
    print("==================================================")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        camera.release()
        print("\nĐã đóng server thu thập dữ liệu.")
