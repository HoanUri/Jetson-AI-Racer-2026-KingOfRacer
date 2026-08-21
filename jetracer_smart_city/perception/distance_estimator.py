"""
Ước lượng khoảng cách & Bộ lọc nhiễu đa khung hình cho JetRacer Smart City.
Loại bỏ False Positive do rung lắc camera và tính toán khoảng cách tương đối tới vạch dừng, biển báo, đèn giao thông.
"""

from collections import deque, Counter
from typing import List, Dict, Any, Optional
from config.settings import (
    STOP_LINE_Y_THRESHOLD, END_ZONE_AREA_THRESHOLD, TEMPORAL_VOTE_FRAMES
)


class TemporalFilter:
    """
    Bộ lọc bỏ nhiễu đa khung hình (Temporal Multi-frame Voting) để tránh nhận diện sai do xe rung lắc.
    Duy trì cửa sổ trượt tích lũy kết quả các frame gần nhất và xác nhận đối tượng ổn định.
    """
    def __init__(self, window_size: int = TEMPORAL_VOTE_FRAMES):
        self.window_size = window_size
        self.detection_history = deque(maxlen=window_size)

    def update(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Cập nhật kết quả nhận diện hiện tại vào lịch sử và trả về danh sách đối tượng đã lọc nhiễu.
        """
        self.detection_history.append(detections)

        # Tích lũy số lần xuất hiện của từng class trong cửa sổ thời gian
        class_counts = Counter()
        latest_det_map = {}

        for frame_dets in self.detection_history:
            for det in frame_dets:
                cname = det["class_name"]
                class_counts[cname] += 1
                # Lưu đối tượng có độ tin cậy cao nhất cho mỗi class
                if cname not in latest_det_map or det["confidence"] > latest_det_map[cname]["confidence"]:
                    latest_det_map[cname] = det

        stable_detections = []
        majority_threshold = max(1, self.window_size // 2)

        for cname, count in class_counts.items():
            if count >= majority_threshold and cname in latest_det_map:
                det = latest_det_map[cname].copy()
                # Hiệu chỉnh độ tin cậy theo tần suất xuất hiện đa khung hình
                det["temporal_confidence"] = round(det["confidence"] * (count / len(self.detection_history)), 4)
                stable_detections.append(det)

        return stable_detections


class DistanceEstimator:
    """
    Phân tích không gian và ước lượng khoảng cách tương đối tới vạch dừng, biển báo và đích.
    """
    def __init__(self, stop_line_y_thresh: float = STOP_LINE_Y_THRESHOLD, end_zone_area_thresh: float = END_ZONE_AREA_THRESHOLD):
        self.stop_line_y_thresh = stop_line_y_thresh
        self.end_zone_area_thresh = end_zone_area_thresh

    def analyze_scene(self, detections: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Phân tích ngữ cảnh khung hình:
        - Biển báo giao thông chủ đạo (Biển hiệu lệnh / Biển cấm)
        - Trạng thái đèn giao thông (Đỏ / Xanh)
        - Khoảng cách vạch dừng stop line (Xa / Gần)
        - Nhận diện đích end_zone và trạng thái hoàn thành lượt chạy
        """
        scene = {
            "sign": None,            # Biển báo ưu tiên cao nhất
            "traffic_light": None,   # "traffic_light_red" hoặc "traffic_light_green"
            "stop_line_detected": False,
            "stop_line_near": False, # True nếu tọa độ Y của vạch dừng >= ngưỡng
            "end_zone_detected": False,
            "arrived_goal": False,   # True nếu diện tích bounding box end_zone >= ngưỡng
            "raw_detections": detections
        }

        sign_priority = [
            "sign_straight", "sign_turn_left", "sign_turn_right",
            "sign_no_left", "sign_no_right"
        ]

        best_sign = None
        highest_sign_conf = 0.0

        for det in detections:
            cname = det["class_name"]
            conf = det.get("temporal_confidence", det["confidence"])
            norm_bbox = det["norm_bbox"]  # [x1, y1, x2, y2] dạng 0-1

            # 1. Nhận diện biển báo
            if cname in sign_priority:
                if conf > highest_sign_conf:
                    highest_sign_conf = conf
                    best_sign = det

            # 2. Nhận diện đèn giao thông
            elif cname in ["traffic_light_red", "traffic_light_green"]:
                if scene["traffic_light"] is None or conf > scene["traffic_light"]["confidence"]:
                    scene["traffic_light"] = det

            # 3. Nhận diện vạch dừng (Stop Line)
            elif cname == "stop_line":
                scene["stop_line_detected"] = True
                bottom_y = norm_bbox[3]  # y2
                if bottom_y >= self.stop_line_y_thresh:
                    scene["stop_line_near"] = True

            # 4. Nhận diện Vùng đích (End Zone)
            elif cname == "end_zone":
                scene["end_zone_detected"] = True
                area = (norm_bbox[2] - norm_bbox[0]) * (norm_bbox[3] - norm_bbox[1])
                if area >= self.end_zone_area_thresh:
                    scene["arrived_goal"] = True

        scene["sign"] = best_sign
        return scene
