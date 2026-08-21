"""
Cấu hình và Hằng số hệ thống cho JetRacer Smart City Challenge 2026.
"""

import os
from pathlib import Path

# Thư mục gốc dự án
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True, parents=True)
MODEL_DIR.mkdir(exist_ok=True, parents=True)

# ---------------------------------------------------------
# Cấu hình danh sách Class nhận diện (Smart City 2026 - 8 Classes)
# ---------------------------------------------------------
CLASSES = [
    "sign_straight",      # Class 0: Biển hiệu lệnh đi thẳng
    "sign_turn_left",     # Class 1: Biển hiệu lệnh rẽ trái
    "sign_turn_right",    # Class 2: Biển hiệu lệnh rẽ phải
    "traffic_light_green",# Class 3: Đèn giao thông xanh
    "traffic_light_red",  # Class 4: Đèn giao thông đỏ
    "stop_line",          # Class 5: Vạch dừng xe
    "end_zone",           # Class 6: Vạch/Vùng về đích
    "sign_one_way"        # Class 7: Biển đường một chiều
]

CLASS_NAME_TO_ID = {name: i for i, name in enumerate(CLASSES)}
CLASS_ID_TO_NAME = {i: name for i, name in enumerate(CLASSES)}

# Đường dẫn file mô hình
DEFAULT_ONNX_PATH = str(MODEL_DIR / "yolov8n_640_tieuchuan.onnx")
DEFAULT_ENGINE_PATH = str(MODEL_DIR / "yolov8n_640_tieuchuan.engine")
DEFAULT_PT_PATH = str(MODEL_DIR / "yolov8n_640_tieuchuan.pt")

# Ngưỡng suy luận AI
CONF_THRESHOLD = 0.45
IOU_THRESHOLD = 0.45
INPUT_WIDTH = 640
INPUT_HEIGHT = 640
HALF_PRECISION = True  # Sử dụng độ chính xác FP16

# ---------------------------------------------------------
# Cấu hình khoảng cách & Bộ lọc nhiễu đa khung hình
# ---------------------------------------------------------
TEMPORAL_VOTE_FRAMES = 5        # Số khung hình tích lũy để xác nhận biển báo/đèn tín hiệu
STOP_LINE_Y_THRESHOLD = 0.70    # Tọa độ Y tương đối (0-1) để xác định đã tới gần vạch dừng
END_ZONE_AREA_THRESHOLD = 0.15  # Tỷ lệ diện tích bounding box end_zone để xác định đã về đích

# ---------------------------------------------------------
# Cấu hình Điều hướng & FSM
# ---------------------------------------------------------
# Ưu tiên hướng rẽ mặc định khi gặp biển cấm mà không có biển hiệu lệnh
DEFAULT_CHOICE_NO_LEFT = "straight"
DEFAULT_CHOICE_NO_RIGHT = "straight"

# Thời gian thực hiện chuyển hướng qua giao lộ (Tính bằng giây)
TURN_EXECUTION_DURATION_SEC = 2.0
STRAIGHT_EXECUTION_DURATION_SEC = 1.5

# ---------------------------------------------------------
# Cấu hình Phần cứng JetRacer (PCA9685 I2C)
# ---------------------------------------------------------
I2C_BUS = 1
PCA9685_ADDRESS = 0x40
STEERING_CHANNEL = 0
THROTTLE_CHANNEL = 1

# Hiệu chỉnh góc lái [-1.0, 1.0] -> Đô PWM Servo
STEERING_CENTER = 0.0
STEERING_GAIN = 1.0
STEERING_OFFSET = 0.0

# Các mức tốc độ động cơ
NORMAL_SPEED = 0.20           # Tốc độ di chuyển bám làn thông thường
APPROACH_SPEED = 0.12         # Tốc độ giảm tốc khi tiến vào giao lộ
INTERSECTION_TURN_SPEED = 0.15# Tốc độ rẽ trong giao lộ
STOP_SPEED = 0.0              # Dừng xe hoàn toàn

# Thông số bộ điều khiển PID cho góc lái
PID_KP = 0.8
PID_KI = 0.0
PID_KD = 0.1

# ---------------------------------------------------------
# Cấu hình Telemetry Log
# ---------------------------------------------------------
LOG_FILE_PATH = str(LOG_DIR / "telemetry_log.csv")
LOG_CSV_HEADER = "timestamp,fps,sign,confidence,decision,latency_ms,control_output,event\n"
