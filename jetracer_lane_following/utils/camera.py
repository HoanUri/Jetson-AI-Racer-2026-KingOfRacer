# -*- coding: utf-8 -*-
"""
CSI Camera Handler cho JetRacer (tích hợp thư viện jetcam).
Hỗ trợ tự động kết nối camera CSI và fallback sang OpenCV nếu cần.
"""

import cv2
import logging

class CSICameraHandler:
    """
    Quản lý luồng hình ảnh từ CSI Camera trên NVIDIA Jetson.
    """
    def __init__(self, width=224, height=224, capture_width=1280, capture_height=720, capture_fps=30, flip_method=0):
        self.width = width
        self.height = height
        self.capture_width = capture_width
        self.capture_height = capture_height
        self.capture_fps = capture_fps
        self.flip_method = flip_method
        self.camera = None
        self.use_jetcam = False

        self._init_camera()

    def _init_camera(self):
        """
        Khởi tạo camera theo thứ tự: jetcam -> OpenCV GStreamer GPU -> OpenCV V4L2 /dev/video0.
        """
        # 1. Thử khởi tạo camera bằng thư viện jetcam.csi_camera
        try:
            from jetcam.csi_camera import CSICamera
            self.camera = CSICamera(
                width=self.width,
                height=self.height,
                capture_width=self.capture_width,
                capture_height=self.capture_height,
                capture_fps=self.capture_fps,
                capture_device=0
            )
            self.camera.running = True
            self.use_jetcam = True
            print("[INFO] Đã khởi tạo thành công CSI Camera bằng 'jetcam'.")
            return
        except Exception as e:
            print(f"[WARNING] jetcam không sẵn sàng ({e}). Chuyển sang dùng OpenCV GStreamer GPU...")

        # 2. Thử dùng OpenCV GStreamer với pipeline tối ưu GPU
        pipeline = (
            f"nvarguscamerasrc sensor-id=0 ! "
            f"video/x-raw(memory:NVMM), width=(int){self.capture_width}, height=(int){self.capture_height}, format=(string)NV12, framerate=(fraction){self.capture_fps}/1 ! "
            f"nvvidconv flip-method={self.flip_method} ! "
            f"video/x-raw, width=(int){self.width}, height=(int){self.height}, format=(string)BGRx ! "
            f"videoconvert ! "
            f"video/x-raw, format=(string)BGR ! appsink drop=1 max-buffers=1"
        )
        self.camera = cv2.VideoCapture(pipeline)
        self.use_jetcam = False
        
        if self.camera.isOpened():
            ret, frame = self.camera.read()
            if ret and frame is not None:
                print("[INFO] Đã kết nối thành công CSI Camera qua OpenCV GStreamer GPU!")
                return
            else:
                self.camera.release()

        # 3. Fallback sang camera mặc định /dev/video0
        print("[WARNING] OpenCV GStreamer không nhận frame. Mở camera mặc định /dev/video0...")
        self.camera = cv2.VideoCapture(0)
        if not self.camera.isOpened():
            self.camera = cv2.VideoCapture(0)

    def read(self):
        """
        Đọc 1 khung hình (frame) mới nhất từ camera.
        
        Returns:
            numpy.ndarray: Ảnh BGR kích thước (height, width, 3)
        """
        if self.use_jetcam:
            return self.camera.value
        else:
            ret, frame = self.camera.read()
            if not ret or frame is None:
                return None
            if frame.shape[0] != self.height or frame.shape[1] != self.width:
                frame = cv2.resize(frame, (self.width, self.height))
            return frame

    def release(self):
        """
        Giải phóng tài nguyên camera khi thoát ứng dụng.
        """
        try:
            if self.use_jetcam and self.camera is not None:
                self.camera.running = False
            elif self.camera is not None and hasattr(self.camera, "release"):
                self.camera.release()
            print("[INFO] Đã đóng tài nguyên Camera an toàn.")
        except Exception as e:
            print(f"[WARNING] Lỗi khi đóng camera: {e}")
