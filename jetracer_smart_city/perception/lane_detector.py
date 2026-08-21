"""
Module Bám Làn Đường (Lane Detector & Center Line Tracking) cho JetRacer.
Tính toán độ lệch tâm làn đường (Offset Error) từ ảnh camera thời gian thực
giúp bộ điều khiển PID liên tục căn xe vào CHÍNH GIỮA LÀN ĐƯỜNG.
"""

import cv2
import numpy as np
from typing import Tuple


class LaneDetector:
    """
    Phát hiện làn đường thời gian thực bằng thuật toán OpenCV (Color Thresholding & Contour Centroid).
    Trả về góc lái tính toán từ độ lệch tâm [-1.0, 1.0] để xe luôn bám giữa làn.
    """
    def __init__(self, roi_y_start: float = 0.55, roi_y_end: float = 0.95):
        self.roi_y_start = roi_y_start
        self.roi_y_end = roi_y_end

    def process(self, frame: np.ndarray) -> Tuple[float, np.ndarray]:
        """
        Tính toán góc lái bám làn đường từ khung hình.
        - Trả về steering_error: Giá trị trong khoảng [-1.0, 1.0] (Âm: Lệch sang phải cần đánh lái trái, Dương: Lệch sang trái cần đánh lái phải).
        - Trả về frame_debug: Ảnh vẽ đường tâm để xem trực quan.
        """
        h, w = frame.shape[:2]
        roi_top = int(h * self.roi_y_start)
        roi_bottom = int(h * self.roi_y_end)
        
        # Cắt vùng quan tâm (ROI - Region of Interest) ở phần dưới mặt đường
        roi = frame[roi_top:roi_bottom, 0:w]
        
        # Chuyển sang không gian màu HSV để lọc màu vạch kẻ đường (Trắng / Vàng)
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        # Ngưỡng màu vạch trắng
        lower_white = np.array([0, 0, 180])
        upper_white = np.array([180, 50, 255])
        mask_white = cv2.inRange(hsv, lower_white, upper_white)

        # Ngưỡng màu vạch vàng
        lower_yellow = np.array([15, 80, 100])
        upper_yellow = np.array([35, 255, 255])
        mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)

        # Gộp mask đường
        mask = cv2.bitwise_or(mask_white, mask_yellow)

        # Loại bỏ nhiễu bằng Morphological Operations
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # Tìm các contours (đường viền vạch kẻ)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        frame_center_x = w / 2.0
        steering_error = 0.0

        lane_centers = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > 300:  # Lọc bớt contour nhiễu nhỏ
                M = cv2.moments(cnt)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    lane_centers.append(cx)

        if len(lane_centers) >= 2:
            # Tìm thấy 2 vạch kẻ làn (Trái & Phải) -> Điểm giữa làn là trung bình cộng 2 vạch
            lane_centers.sort()
            track_center_x = (lane_centers[0] + lane_centers[-1]) / 2.0
            error_pixels = track_center_x - frame_center_x
            steering_error = error_pixels / (w / 2.0)
        elif len(lane_centers) == 1:
            # Chỉ thấy 1 vạch kẻ đường -> Ước lượng giữ khoảng cách an toàn với vạch đó
            cx = lane_centers[0]
            if cx < frame_center_x:
                # Vạch bên trái -> Căn xe sang bên phải một khoảng lệch 120 pixels
                track_center_x = cx + 120
            else:
                # Vạch bên phải -> Căn xe sang bên trái một khoảng lệch 120 pixels
                track_center_x = cx - 120
            error_pixels = track_center_x - frame_center_x
            steering_error = error_pixels / (w / 2.0)
        else:
            # Không thấy vạch kẻ -> Giữ nguyên hướng lái trước đó
            steering_error = 0.0

        steering_error = float(np.clip(steering_error, -1.0, 1.0))
        return steering_error, mask
