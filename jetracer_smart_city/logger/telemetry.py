"""
Module Telemetry Logger Ghi log thời gian thực bất đồng bộ cho JetRacer Smart City.
Ghi log vào file CSV sử dụng luồng Worker Thread và Hàng đợi Queue để đảm bảo độ trễ 0 ms trên luồng AI chính.
Định dạng file CSV tiêu chuẩn:
timestamp,fps,sign,confidence,decision,latency_ms,control_output,event
"""

import time
import queue
import threading
from typing import Optional
from config.settings import LOG_FILE_PATH, LOG_CSV_HEADER


class TelemetryLogger:
    def __init__(self, log_path: str = LOG_FILE_PATH):
        self.log_path = log_path
        self.queue = queue.Queue()
        self.running = True
        
        # Khởi tạo file CSV với tiêu đề header
        with open(self.log_path, "w", encoding="utf-8") as f:
            f.write(LOG_CSV_HEADER)

        # Khởi chạy luồng ghi log background
        self.worker_thread = threading.Thread(target=self._worker, daemon=True)
        self.worker_thread.start()
        print(f"[TelemetryLogger] Khởi tạo Async Logger thành công. File log: {self.log_path}")

    def log(self, fps: float, sign: str, confidence: float, decision: str, latency_ms: float, control_output: str, event: str):
        """
        Đưa dòng log vào hàng đợi (Queue). Hàm chạy nhanh, không gây block luồng chính.
        """
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S") + f".{int(time.time() * 1000) % 1000:03d}"
        entry = f"{timestamp},{fps:.2f},{sign},{confidence:.4f},{decision},{latency_ms:.2f},\"{control_output}\",\"{event}\"\n"
        self.queue.put(entry)

    def _worker(self):
        """
        Luồng Worker Thread liên tục rút dữ liệu từ Queue và ghi vào đĩa đệm.
        """
        with open(self.log_path, "a", encoding="utf-8") as f:
            while self.running or not self.queue.empty():
                try:
                    entry = self.queue.get(timeout=0.2)
                    f.write(entry)
                    f.flush()
                    self.queue.task_done()
                except queue.Empty:
                    continue

    def close(self):
        """
        Ghi toàn bộ log còn lại trong hàng đợi và đóng luồng an toàn.
        """
        self.running = False
        self.queue.join()
        print("[TelemetryLogger] Đã đóng luồng Async Telemetry Logger an toàn.")
