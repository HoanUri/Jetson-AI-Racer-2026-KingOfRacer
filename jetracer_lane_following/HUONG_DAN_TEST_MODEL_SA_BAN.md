# 🏎️ HƯỚNG DẪN THỬ NGHIỆM SA BÀN THỰC TẾ & CHỌN MÔ HÌNH JETRACER

Tài liệu này tổng hợp **Bảng xếp hạng 9 Mô hình AI**, **Top 3 Mô hình Xuất sắc nhất** và **Hướng dẫn chọn mô hình theo từng điều kiện sa bàn thực tế trên trường**.

---

## 🏆 BẢNG XẾP HẠNG 9 MÔ HÌNH AI ĐÃ ĐÁNH GIÁ (OFFLINE EVALUATION)

| HẠNG | PRESET | TÊN FILE WEIGHTS (.pth) | BACKBONE | ĐỘ CHÍNH XÁC (±0.10) | DUNG LƯỢNG | TỐC ĐỘ CPU / JETSON |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| 🥇 **1** | **Preset 4** | `model_resnet34_combo4ideas_crop45_lr5e4_ep60.pth` | **ResNet34** | **99.3%** | 81.3 MB | 36.7 ms (~27.2 FPS) |
| 🥈 **2** | **Preset 6** | `model_effb0_combo4ideas_crop45_cosine_ep50.pth` | **EfficientNet-B0** | **99.0%** | **15.6 MB** | 40.5 ms (~24.6 FPS) |
| 🥉 **3** | **Preset 5** | `model_mobilenetv3_smooth.pth` | **MobileNetV3** | **98.7%** | **5.9 MB** | 16.8 ms (~59.2 FPS) |
| **4** | **Preset 9** | `model_convnext_cosine_crop45_ep30.pth` | **ConvNeXt-Tiny** | **96.1%** | 106.2 MB | 75.0 ms (~13.3 FPS) |
| **5** | **Preset 7** | `model_mobilenetv2_hardcorner2.5_crop45_ep30.pth` | **MobileNetV2** | **95.5%** | **8.7 MB** | 34.0 ms (~29.3 FPS) |
| **6** | **Preset 8** | `model_shufflenetv2_cutout_crop45_ep30.pth` | **ShuffleNetV2** | **94.0%** | ⚡ **5.0 MB** | ⚡ **9.5 ms (~104 FPS)** |
| **7** | **Preset 1** | `model_combo_4ideas.pth` | **ResNet18** | **90.0%** | 42.7 MB | 35.4 ms (~28.2 FPS) |
| **8** | **Preset 3** | `model_resnet34_combo.pth` | **ResNet34** | **64.4%** | 81.3 MB | 54.1 ms (~18.5 FPS) |
| **9** | **Preset 2** | `model_basic_crop50.pth` | **ResNet18** | **60.9%** | 42.7 MB | 36.5 ms (~27.3 FPS) |

---

## 🎯 KHI NÀO NÊN DÙNG MÔ HÌNH NÀO TRÊN SA BÀN THỰC TẾ?

### 1. 🥇 **Mô Hình Quán Quân Cần Độ Chính Xác Tuyệt Đối: Preset [4]**
* **File weights:** `model_resnet34_combo4ideas_crop45_lr5e4_ep60.pth`
* **Đặc điểm:** Mạng ResNet34 train sâu 60 Epochs, đạt độ chính xác **99.3%** (MAE sai số bẻ lái chỉ 0.0156).
* **DÙNG KHI NÀO:** 
  - Sa bàn thi đấu chính thức có các **góc cua ngoằn ngoèo, vạch kẻ đường mờ** hoặc nhiều khúc ngoặt liên tiếp.
  - Cần xe giữ sát tâm đường tuyệt đối không bị trượt.
* **Lệnh khởi động trên xe:** `python main.py 4`

---

### 2. 🥈 **Mô Hình Cân Bằng Nhất (Chính Xác Cao + Rất Nhẹ): Preset [6]**
* **File weights:** `model_effb0_combo4ideas_crop45_cosine_ep50.pth`
* **Đặc điểm:** Mạng EfficientNet-B0 Cosine LR, độ chính xác **99.0%**, dung lượng siêu gọn **15.6 MB**.
* **DÙNG KHI NÀO:**
  - Muốn xe chạy vừa mượt, vừa chính xác cao mà **không tốn nhiều RAM/GPU** trên Jetson.
* **Lệnh khởi động trên xe:** `python main.py 6`

---

### 3. ⚡ **Mô Hình Tốc Độ Max FPS + Chống Nhiễu Sa Bàn: Preset [8]**
* **File weights:** `model_shufflenetv2_cutout_crop45_ep30.pth`
* **Đặc điểm:** ShuffleNetV2 1.0x + Random Cutout Augmentation, dung lượng nhỏ nhất **5.0 MB**, tốc độ xử lý kỷ lục **104 FPS**.
* **DÙNG KHI NÀO:**
  - Xe chạy ở **mức ga 100% Throttle (tốc độ max)** cần phản hồi góc lái ngay tức thì.
  - Nắng sa bàn bị chói, có vệt **bóng râm ngả trên mặt đường** hoặc vết bẩn sa bàn.
* **Lệnh khởi động trên xe:** `python main.py 8`

---

### 4. 🎯 **Mô Hình Ôm Cua Gắt Tốc Độ Cao: Preset [7]**
* **File weights:** `model_mobilenetv2_hardcorner2.5_crop45_ep30.pth`
* **Đặc điểm:** MobileNetV2 + Hard Corner Mining 2.5x (tăng 2.5 lần trọng số loss khi $|x| > 0.35$).
* **DÙNG KHI NÀO:**
  - Sa bàn thực tế có các **góc cua gấp sát lề** mà các mô hình khác bị đi thẳng hoặc cắt qua lề.
* **Lệnh khởi động trên xe:** `python main.py 7`

---

## 🚀 CÁC LỆNH KHỞI ĐỘNG VÀ TEST NHANH TRÊN TRƯỜNG

1. **Khởi động xe với Mô hình Quán quân (Preset 4):**
   ```bash
   python main.py 4
   ```

2. **Khởi động xe với Mô hình Siêu Nhẹ 15MB (Preset 6):**
   ```bash
   python main.py 6
   ```

3. **Xem trực quan góc bẻ lái AI dự đoán trên màn hình:**
   ```bash
   python scripts/visualize_offline.py
   ```

4. **Đánh giá lại chỉ số toàn bộ các mô hình:**
   ```bash
   python scripts/evaluate.py
   ```

5. **Mở luồng Web theo dõi Telemetry trực tiếp khi xe chạy:**
   * Mở trình duyệt gõ: `http://<IP_CỦA_JETSON>:5002`

---

## 🛡️ AN TOÀN KHI THỬ NGHIỆM
- Nhấn **`Ctrl + C`** trên Terminal bất kỳ lúc nào để **KÍCH HOẠT DỪNG XE AN TOÀN NGAY LẬP TỨC**.
