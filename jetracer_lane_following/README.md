# 🏎️ JetRacer Lane Following - Dự Án Mã Nguồn Thi Đấu Xe Tự Lái Bám Đường

Hệ thống mã nguồn mở được thiết kế tối ưu cho **NVIDIA JetRacer (Jetson Nano / Jetson Orin)** tham gia các cuộc thi lập trình xe tự hành bám sa bàn (Lane Following / Line Following).

---

## 🌟 Các Tính Năng Nổi Bật

1. **Bộ Điều Khiển PID Mượt Mà**: Tính toán góc lái dựa trên sai số độ lệch tâm đường $\Delta x$, loại bỏ tình trạng lắc/giật lái khi vào cua.
2. **Chiến Lược Tốc Độ Linh Hoạt (Dynamic Throttle)**: Tự động vọt tốc tối đa trên các đoạn đường thẳng và hãm phanh an toàn khi vào các cua gấp.
3. **Tối Ưu Siêu Tốc TensorRT (`torch2trt`)**: Chuyển đổi mô hình PyTorch sang TensorRT (FP16) giúp đạt **30 - 60+ FPS** trên Jetson GPU.
4. **Cơ Chế Dừng An Toàn (Emergency Safety Stop)**: Ngắt ga và trả thẳng lái tức thì khi nhấn `Ctrl + C` hoặc xảy ra sự cố.
5. **CSI Camera / Jetcam Handler**: Tự động hỗ trợ CSI camera phần cứng với luồng xử lý ảnh GPU tối ưu.

---

## 📁 Cấu Trúc Dự Án

```text
jetracer_lane_following/
├── config.py             # File cấu hình tham số (PID, Throttle, Camera, Crop ROI)
├── main.py               # Script chính chạy xe thi đấu
├── README.md             # Hướng dẫn chi tiết sử dụng
├── models/               # Thư mục chứa weights mô hình (.pth và .pth TensorRT)
│   └── .gitkeep
├── utils/                # Thư mục mô-đun hỗ trợ
│   ├── __init__.py
│   ├── camera.py         # Quản lý CSI Camera (Jetcam + OpenCV Fallback)
│   ├── pid.py            # Bộ điều khiển góc lái PID
│   ├── preprocess.py     # Tiền xử lý Tensor ảnh GPU (Crop, Resize, Normalize)
│   └── trt_helper.py     # Nạp và chuyển đổi mô hình TensorRT
└── scripts/
    └── train.py          # Script huấn luyện mô hình PyTorch (ResNet18/34)
```

---

## 🚀 Hướng Dẫn Sử Dụng Từng Bước

### Bước 1: Cài Đặt Thư Viện Chuẩn Cho JetRacer

Mở cửa sổ Terminal trên bo mạch Jetson và cài đặt các phụ thuộc:

```bash
# 1. Cài đặt Jetcam (Nếu chưa có)
git clone https://github.com/NVIDIA-AI-IOT/jetcam
cd jetcam
sudo python3 setup.py install
cd ..

# 2. Cài đặt JetRacer (Nếu chưa có)
git clone https://github.com/NVIDIA-AI-IOT/jetracer
cd jetracer
sudo python3 setup.py install
cd ..

# 3. Cài đặt torch2trt (Để tối ưu TensorRT FPS cao)
git clone https://github.com/NVIDIA-AI-IOT/torch2trt
cd torch2trt
sudo python3 setup.py install --fp16
cd ..
```

---

### Bước 2: Cân Chỉnh Phần Cứng Xe (Calibration)

Trước khi chạy thi đấu, cần mở `config.py` và căn chỉnh các hệ số phần cứng cho xe của bạn:

```python
JETRACER_CONFIG = {
    "steering_gain": 0.65,     # Tăng/giảm độ nhạy góc lái (-1.0 đến 1.0)
    "steering_offset": 0.0,    # Điều chỉnh offset nếu xe bị xỉa lái khi đi thẳng
    "throttle_gain": 0.8,      # Giới hạn mức ga tối đa an toàn của động cơ
}
```

---

### Bước 3: Thu Thập Dữ Liệu & Huấn Luyện Mô Hình AI

1. Khởi động xe và đặt lên sa bàn để thu thập khoảng **1,000 - 3,000 ảnh** ở các góc cua, đường thẳng, ngã tư khác nhau.
2. Đặt dữ liệu ảnh vào thư mục `dataset/` với định dạng tên file gán nhãn vị trí điểm tâm đường: `xy_<x>_<y>_<id>.jpg`.
3. Chạy script huấn luyện PyTorch:

```bash
python3 scripts/train.py
```

Sau khi train xong, mô hình tốt nhất sẽ tự động được lưu tại: `models/best_steering_model.pth`.

---

### Bước 4: Tối Ưu Mô Hình Sang TensorRT (FP16)

Để chạy xe đạt FPS tối đa (30-60 FPS) khi thi đấu, hãy bật cài đặt TensorRT trong `config.py`:

```python
MODEL_CONFIG = {
    "pth_path": "models/best_steering_model.pth",
    "use_tensorrt": True,
    "trt_path": "models/best_steering_model_trt.pth",
    "backbone": "resnet18",
}
```

Khi chạy `main.py` lần đầu tiên, chương trình sẽ **tự động tối ưu và chuyển đổi** file `.pth` sang `.pth_trt` chuẩn TensorRT FP16.

---

### Bước 5: Chạy Xe Thi Đấu (Competition Run)

Đặt xe lên vạch xuất phát trên sa bàn và gõ lệnh:

```bash
python3 main.py
```

* Để **DỪNG XE khẩn cấp**, nhấn tổ hợp phím **`Ctrl + C`** trên Terminal.

---

## 🏆 Kỹ Thuật Tối Ưu Thi Đấu (Tips for Winning)

1. **Tinh chỉnh PID (`config.py`)**:
   - Tăng `Kp` nếu xe phản ứng chậm với cua.
   - Tăng `Kd` nếu xe bị lắc lư (oscillation) liên tục khi đi thẳng.
2. **Tinh chỉnh Dynamic Throttle (`config.py`)**:
   - Tăng `max_throttle` để xe bức tốc tối đa ở đường thẳng dài.
   - Giảm `min_throttle` nếu xe có nguy cơ văng lề ở các đoạn cua gấp 90 độ.
3. **Crop ROI (`config.py`)**:
   - Điều chỉnh `crop_top_ratio` (mặc định `0.35`) để mô hình chỉ tập trung nhìn vào vạch kẻ đường/mặt đường phía trước xe, loại bỏ nhiễu từ ánh đèn khán giả hoặc môi trường bên ngoài sa bàn.
