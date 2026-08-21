"""
Script Thu Thập Dữ Liệu Ảnh & Video Sa Bàn Cho JetRacer Smart City.
Tích hợp Web Server MJPEG Streamer xem trực tiếp Camera trên trình duyệt Laptop!

Hướng dẫn sử dụng:
  python3 scripts/collect_dataset.py --source csi --port 8080

Mở trình duyệt trên Laptop gõ:
  http://<IP_CUA_JETSON>:8080   (Ví dụ: http://10.3.93.91:8080)
"""

import os
import sys
import time
import socket
import argparse
import select
import threading
import cv2
import numpy as np
from pathlib import Path
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn

# Đảm bảo UTF-8 stdout cho Windows/Linux
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_IMG_DIR = BASE_DIR / "dataset" / "raw"
RAW_VID_DIR = BASE_DIR / "dataset" / "raw_videos"

RAW_IMG_DIR.mkdir(parents=True, exist_ok=True)
RAW_VID_DIR.mkdir(parents=True, exist_ok=True)

# Biến toàn cục cho Web Streamer
latest_frame_jpeg = None
frame_lock = threading.Lock()
is_running = True

def get_local_ip():
    """Lấy IP thực tế của Jetson"""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"

class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    """Server HTTP đa luồng"""
    daemon_threads = True

class CamStreamHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass  # Tắt log spam HTTP request trên terminal

    def do_GET(self):
        global latest_frame_jpeg, is_running
        if self.path == '/':
            self.send_response(200)
            self.send_header('Content-type', 'text/html; charset=utf-8')
            self.end_headers()
            html = """
            <!DOCTYPE html>
            <html>
            <head>
                <meta charset="utf-8">
                <title>JetRacer CSI Camera Stream</title>
                <style>
                    body { background: #0f172a; color: #f8fafc; font-family: system-ui, sans-serif; text-align: center; margin: 0; padding: 20px; }
                    h1 { color: #38bdf8; font-size: 24px; margin-bottom: 10px; }
                    .card { background: #1e293b; padding: 15px; border-radius: 12px; display: inline-block; box-shadow: 0 10px 25px rgba(0,0,0,0.5); }
                    img { width: 100%; max-width: 800px; border-radius: 8px; border: 3px solid #38bdf8; }
                    .status { margin-top: 10px; font-weight: bold; color: #4ade80; }
                </style>
            </head>
            <body>
                <div class="card">
                    <h1>🏎️ JetRacer CSI Camera Live Stream</h1>
                    <img src="/video_feed" alt="Camera Feed..."/>
                    <div class="status">🟢 LIVE STREAMING VIA WEBSERVER</div>
                </div>
            </body>
            </html>
            """
            self.wfile.write(html.encode('utf-8'))
        elif self.path == '/video_feed':
            self.send_response(200)
            self.send_header('Content-type', 'multipart/x-mixed-replace; boundary=frame')
            self.end_headers()
            while is_running:
                with frame_lock:
                    if latest_frame_jpeg is None:
                        time.sleep(0.03)
                        continue
                    jpeg_bytes = latest_frame_jpeg
                try:
                    self.wfile.write(b'--frame\r\n')
                    self.send_header('Content-type', 'image/jpeg')
                    self.send_header('Content-length', len(jpeg_bytes))
                    self.end_headers()
                    self.wfile.write(jpeg_bytes)
                    self.wfile.write(b'\r\n')
                    time.sleep(0.03)
                except Exception:
                    break

def start_web_server(port=8080):
    server = ThreadedHTTPServer(('0.0.0.0', port), CamStreamHandler)
    server.serve_forever()

def gstreamer_pipeline(
    sensor_id=0,
    capture_width=1280,
    capture_height=720,
    display_width=640,
    display_height=480,
    framerate=30,
    flip_method=0,
):
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        f"video/x-raw(memory:NVMM), width=(int){capture_width}, height=(int){capture_height}, framerate=(fraction){framerate}/1 ! "
        f"nvvidconv flip-method={flip_method} ! "
        f"video/x-raw, width=(int){display_width}, height=(int){display_height}, format=(string)BGRx ! "
        f"videoconvert ! video/x-raw, format=(string)BGR ! appsink"
    )

def is_enter_pressed():
    if sys.platform == "win32":
        import msvcrt
        if msvcrt.kbhit():
            key = msvcrt.getch()
            return True
        return False
    else:
        dr, _, _ = select.select([sys.stdin], [], [], 0)
        if dr:
            sys.stdin.readline()
            return True
        return False

def main():
    global latest_frame_jpeg, is_running
    parser = argparse.ArgumentParser(description="Script Thu Thập Ảnh & Video Sa Bàn")
    parser.add_argument("--source", type=str, default="0", help="Nguồn camera: ID (0), 'csi', hoặc đường dẫn video")
    parser.add_argument("--flip", type=int, default=0, help="Lật ảnh (0: không lật, 2: lật 180 độ)")
    parser.add_argument("--port", type=int, default=8080, help="Cổng Web Server MJPEG Stream (Mặc định 8080)")
    args = parser.parse_args()

    if args.source == "csi":
        cap = cv2.VideoCapture(gstreamer_pipeline(flip_method=args.flip), cv2.CAP_GSTREAMER)
    elif args.source.isdigit():
        cap = cv2.VideoCapture(int(args.source))
    else:
        cap = cv2.VideoCapture(args.source)

    if not cap.isOpened():
        print(f"❌ [LỖI] Không thể mở camera nguồn: {args.source}")
        return

    local_ip = get_local_ip()

    # Khởi chạy luồng Web Server ngầm
    web_thread = threading.Thread(target=start_web_server, args=(args.port,), daemon=True)
    web_thread.start()

    print("=" * 70)
    print(" 📸 CÔNG CỤ THU THẬP DỮ LIỆU SA BÀN SMART CITY + WEB STREAM ")
    print("=" * 70)
    print(f"🌐 ĐƯỜNG DẪN XEM TRỰC TIẾP CAMERA TRÊN LAPTOP:")
    print(f"👉 Mở trình duyệt web (Chrome/Edge) gõ: http://{local_ip}:{args.port}")
    print(f"📁 Video lưu tại: {RAW_VID_DIR}")
    print("=" * 70)

    print("\n👉 Đã sẵn sàng camera!")
    input("⌨️  Nhấn phím [ENTER] trên Terminal để BẮT ĐẦU quay video...")

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    vid_filename = RAW_VID_DIR / f"track_{timestamp}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    
    ret, frame = cap.read()
    if not ret:
        print("❌ Lỗi không đọc được frame từ camera.")
        cap.release()
        return

    h, w = frame.shape[:2]
    video_writer = cv2.VideoWriter(str(vid_filename), fourcc, 30.0, (w, h))

    print("\n" + "=" * 70)
    print(f"🔴 BẮT ĐẦU QUAY VIDEO: {vid_filename.name}")
    print("⌨️  Đang quay... Khi đẩy xe xong, nhấn [ENTER] (hoặc Ctrl+C) để DỪNG quay.")
    print("=" * 70 + "\n")

    start_time = time.time()
    frame_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("⚠️ Kết thúc luồng camera.")
                break

            # Encode frame sang JPEG cho Web Stream
            ret_jpg, jpeg_buf = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
            if ret_jpg:
                with frame_lock:
                    latest_frame_jpeg = jpeg_buf.tobytes()

            video_writer.write(frame)
            frame_count += 1
            elapsed = time.time() - start_time

            if frame_count % 15 == 0:
                sys.stdout.write(f"\r🔴 [ĐANG QUAY] {elapsed:.1f}s | {frame_count} frames recorded | (Xem Live: http://{local_ip}:{args.port})")
                sys.stdout.flush()

            if is_enter_pressed():
                print("\n\n⏹️ ĐÃ DỪNG QUAY VIDEO BẰNG PHÍM ENTER!")
                break

    except KeyboardInterrupt:
        print("\n\n⏹️ Đã dừng quay video (Ctrl+C).")
    finally:
        is_running = False
        video_writer.release()
        cap.release()
        print("=" * 70)
        print(f"🎉 ĐÃ LƯU FILE VIDEO HOÀN CHỈNH: {vid_filename.name}")
        print(f"   Vị trí: {vid_filename}")
        print(f"   Thời lượng: {time.time() - start_time:.1f}s | Frame: {frame_count} | Dung lượng: {os.path.getsize(vid_filename) / (1024*1024):.2f} MB")
        print("=" * 70)

if __name__ == "__main__":
    main()
