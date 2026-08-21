# -*- coding: utf-8 -*-
"""
Script Kiểm tra Camera CSI & Điều khiển Xe JetRacer qua Giao diện Web.
Hỗ trợ cả xe 2-chip I2C (0x40/0x60) và 1-chip I2C (0x40 Waveshare/Single Board).
Truy cập từ trình duyệt: http://<IP_XE>:5000
"""

import time
import cv2
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn

from utils.car_handler import SmartJetRacer
from utils.camera import CSICameraHandler

# Khởi tạo phần cứng xe bằng SmartJetRacer
car = SmartJetRacer(steering_gain=0.8, steering_offset=0.0, throttle_gain=0.8)
car_connected = (car.car is not None or car.is_single_board)

# Khởi tạo Camera CSI (Chuẩn FPS=60 cho cảm biến IMX219)
camera = CSICameraHandler(width=320, height=240, capture_width=1280, capture_height=720, capture_fps=60)

HTML_PAGE = """<!DOCTYPE html>
<html>
<head>
    <title>JetRacer Live Camera & Hardware Test</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
        body { font-family: Arial, sans-serif; text-align: center; background: #121212; color: #fff; margin: 0; padding: 20px; }
        h1 { color: #00e676; }
        .card { background: #1e1e1e; padding: 20px; border-radius: 12px; max-width: 600px; margin: auto; box-shadow: 0 4px 10px rgba(0,0,0,0.5); }
        img { width: 100%; max-width: 480px; border-radius: 8px; border: 2px solid #333; }
        .btn-group { margin-top: 20px; display: flex; flex-wrap: wrap; justify-content: center; gap: 10px; }
        button { padding: 12px 24px; font-size: 16px; font-weight: bold; border: none; border-radius: 8px; cursor: pointer; transition: 0.2s; }
        .btn-left { background: #29b6f6; color: #000; }
        .btn-center { background: #ab47bc; color: #fff; }
        .btn-right { background: #ffa726; color: #000; }
        .btn-drive { background: #66bb6a; color: #000; }
        .btn-stop { background: #ef5350; color: #fff; }
        button:hover { opacity: 0.8; transform: scale(1.05); }
        .status { margin-top: 15px; color: #00e676; font-size: 14px; }
    </style>
</head>
<body>
    <div class="card">
        <h1>🏎️ JetRacer Test Camera & Hardware</h1>
        <p>Xem trực tiếp Camera CSI và thử nghiệm bẻ lái/động cơ</p>
        <img src="/video_feed" alt="Camera Stream">
        
        <h3>🎮 Điều khiển Thử Phần Cứng</h3>
        <div class="btn-group">
            <button class="btn-left" onclick="sendCmd('left')">⬅️ Lái Trái Cực Đại</button>
            <button class="btn-center" onclick="sendCmd('center')">⏺️ Trả Thẳng</button>
            <button class="btn-right" onclick="sendCmd('right')">➡️ Lái Phải Cực Đại</button>
        </div>
        <div class="btn-group">
            <button class="btn-drive" onclick="sendCmd('drive')">▶️ Chạy Tiến (1s)</button>
            <button class="btn-stop" onclick="sendCmd('stop')">⏹️ Dừng Tức Thì</button>
        </div>
        <div class="status" id="status">Sẵn sàng gửi lệnh...</div>
    </div>

    <script>
        function sendCmd(cmd) {
            fetch('/control?cmd=' + cmd)
                .then(r => r.text())
                .then(txt => document.getElementById('status').innerText = txt);
        }
    </script>
</body>
</html>
"""

class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    """Handle requests in a separate thread."""

class CamHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        global car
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
                time.sleep(0.04)
        elif self.path.startswith('/control'):
            from urllib.parse import parse_qs, urlparse
            query = parse_qs(urlparse(self.path).query)
            cmd = query.get('cmd', [''])[0]
            msg = "Đã gửi lệnh: " + cmd
            
            if cmd == 'left':
                car.set_steering(1.0)
            elif cmd == 'center':
                car.stop()
            elif cmd == 'right':
                car.set_steering(-1.0)
            elif cmd == 'drive':
                car.set_throttle(0.3)
                threading.Thread(target=self._stop_after, args=(1.0,)).start()
            elif cmd == 'stop':
                car.stop()
                
            self.send_response(200)
            self.send_header('Content-type', 'text/plain; charset=utf-8')
            self.end_headers()
            self.wfile.write(msg.encode('utf-8'))

    def _stop_after(self, delay):
        time.sleep(delay)
        car.set_throttle(0.0)

    def log_message(self, format, *args):
        return

if __name__ == '__main__':
    server = ThreadedHTTPServer(('0.0.0.0', 5000), CamHandler)
    print("==================================================")
    print(" 🚀 ĐÃ MỞ SERVER TEST CAMERA & PHẦN CỨNG JETRACER ")
    print(" Mở trình duyệt truy cập: http://172.20.10.2:5000 ")
    print("==================================================")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        car.stop()
        camera.release()
        print("\nĐã đóng server test.")
