# HƯỚNG DẪN SỬ DỤNG CODEBASE JETRACER SMART CITY 2026

Chào mừng bạn đến với dự án **Bài 2 - Smart City** thuộc cuộc thi *Jetson AI Racer Challenge 2026*.  
Tài liệu README này sẽ hướng dẫn chi tiết từng bước từ khâu **Huấn luyện mô hình AI (Training)**, cấu hình phần cứng, kiểm thử cho tới vận hành xe tự hành.

---

## 📌 TỔNG QUAN HỆ THỐNG

Codebase được thiết kế tối ưu hóa tốc độ xử lý thời gian thực trên NVIDIA Jetson Nano / Orin Nano với:
- **Thị giác máy tính (Perception):** YOLOv8 TensorRT FP16 suy luận độ trễ thấp, kết hợp bộ lọc nhiễu đa khung hình (Temporal Multi-frame Voting) & ước lượng khoảng cách.
- **Bộ điều hướng (Navigation):** Máy trạng thái hữu hạn (FSM) xử lý logic giao lộ, biển hiệu lệnh, biển cấm, đèn tín hiệu giao thông và dừng xe tại vạch/đích.
- **Điều khiển phần cứng (Actuator Controller):** PCA9685 I2C Servo/Motor controller tích hợp bộ điều khiển góc lái PID mượt mà.
- **Hệ thống Ghi log (Async Telemetry Logger):** Luồng Worker Thread chạy ngầm ghi log định dạng `.csv` chuẩn mà không gây lag luồng xử lý AI.

---

## 🎓 HƯỚNG DẪN HUẤN LUYỆN MÔ HÌNH (TRAINING GUIDE TỪ A-Z)

Nếu bạn chưa có mô hình và muốn tự huấn luyện (train) mô hình YOLOv8 cho sa bàn Smart City, hãy thực hiện theo 3 bước đơn giản sau:

### BƯỚC A: Dán nhãn tập ảnh (Dataset Labeling)
1. Chụp ảnh hoặc quay video sa bàn thực tế (biển hiệu lệnh, biển cấm, đèn giao thông, vạch dừng, đích).
2. Upload bộ ảnh lên trang web miễn phí **[Roboflow.com](https://roboflow.com)** hoặc dùng công cụ **LabelImg**.
3. Khai báo đúng 8 nhãn (class) tên chuẩn sau:
   - `0: sign_straight` (Biển đi thẳng)
   - `1: sign_turn_left` (Biển rẽ trái)
   - `2: sign_turn_right` (Biển rẽ phải)
   - `3: traffic_light_green` (Đèn xanh)
   - `4: traffic_light_red` (Đèn đỏ)
   - `5: stop_line` (Vạch dừng xe)
   - `6: end_zone` (Vạch/Vùng về đích)
   - `7: sign_one_way` (Biển đường một chiều)
4. Export tập dữ liệu ở định dạng **YOLOv8 PyTorch**. Giải nén tập dữ liệu thu được vào một thư mục (ví dụ `dataset/smart_city/`).

### BƯỚC B: Cấu hình File `config/smart_city_dataset.yaml`
Mở file `config/smart_city_dataset.yaml` và sửa lại đường dẫn `path` trỏ tới thư mục chứa ảnh train/val vừa tải về:
```yaml
path: C:/duong_dan_den/dataset/smart_city  # Đường dẫn tới thư mục dataset của bạn
train: images/train
val: images/val
nc: 9
names:
  0: sign_straight
  1: sign_turn_left
  2: sign_turn_right
  3: sign_no_left
  4: sign_no_right
  5: traffic_light_red
  6: traffic_light_green
  7: stop_line
  8: end_zone
```

### BƯỚC C: Khởi chạy Lệnh Huấn luyện (Train)
Chạy script huấn luyện đã được tích hợp sẵn:
```bash
python scripts/train_yolo.py --data config/smart_city_dataset.yaml --epochs 50 --batch 16
```
- Khi chạy xong, script sẽ **tự động copy file trọng số tốt nhất (`best.pt`)** vào vị trí chuẩn `models/yolov8n.pt`.

---

## 🚀 QUY TRÌNH CHẠY DỰ ÁN TRÊN JETRACER

Sau khi đã có file `models/yolov8n.pt` (hoặc test thử ở chế độ Mock):

### BƯỚC 1: Convert mô hình sang TensorRT FP16 Engine
Chạy lệnh convert file `.pt` sang `.engine` FP16 tối ưu độ trễ cho NVIDIA Jetson:
```bash
python scripts/export_yolo_tensorrt.py --weights models/yolov8n.pt
```

### BƯỚC 2: Chạy Benchmark kiểm thử hiệu năng
Chạy thử nghiệm kiểm tra tốc độ xử lý FPS và Latency:
```bash
python scripts/benchmark_mock_test.py
```
- ✅ **Latency tiêu chuẩn:** $\le 300\text{ ms}$
- ✅ **FPS tiêu chuẩn:** $\ge 20\text{ FPS}$

### BƯỚC 3: Thả xe tự hành trên sa bàn thực tế
1. **Chạy với Camera CSI của Jetson:**
   ```bash
   python main.py --source csi
   ```
2. **Chạy thử nghiệm trên PC với USB Camera / Video:**
   ```bash
   python main.py --source 0 --show
   ```

---

## ⚙️ HIỆU CHỈNH THÔNG SỐ (CALIBRATION)

Tất cả các thông số có thể hiệu chỉnh nằm trong file [`config/settings.py`](file:///c:/Users/block/.gemini/antigravity-ide/scratch/jetracer_smart_city/config/settings.py):

1. **Góc lái (Steering Calibration):**
   - `STEERING_OFFSET`: Tinh chỉnh lệch góc lái nếu xe đi thẳng bị lệch sang trái/phải.
   - `STEERING_GAIN`: Hệ số khuếch đại góc lái.
2. **Mức tốc độ động cơ (Speed Calibration):**
   - `NORMAL_SPEED`: Tốc độ chạy thẳng bám làn (mặc định `0.20`).
   - `APPROACH_SPEED`: Tốc độ giảm tốc khi tới gần giao lộ/biển báo (mặc định `0.12`).
   - `INTERSECTION_TURN_SPEED`: Tốc độ khi xe rẽ trong giao lộ (mặc định `0.15`).
3. **Bộ điều khiển PID (`PID_KP`, `PID_KD`):**
   - Điều chỉnh hệ số $P$ và $D$ để xe bám làn mượt mà, không bị đảo lắc.

---

## 📊 ĐỊNH DẠNG LOG FILE THI ĐẤU

File log được ghi tự động bất đồng bộ vào `logs/telemetry_log.csv` theo chuẩn quy định thi đấu:
```csv
timestamp,fps,sign,confidence,decision,latency_ms,control_output,event
2026-08-18 23:49:31.578,31.21,none,0.0000,straight,32.04,"steer=+0.00, throttle=0.20","none"
2026-08-18 23:49:31.754,91.52,sign_turn_right,0.9200,right,10.93,"steer=+0.75, throttle=0.15","Detected sign_turn_right, Decision=right"
```
