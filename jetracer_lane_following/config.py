# -*- coding: utf-8 -*-
"""
File cấu hình hệ thống xe JetRacer thi đấu bám đường (Lane Following).
Chứa toàn bộ tham số căn chỉnh phần cứng, bộ điều khiển PID, camera và mô hình AI.
"""

import os

# ==========================================
# 1. CẤU HÌNH CAMERA (CSI Camera / Jetcam)
# ==========================================
CAMERA_CONFIG = {
    "width": 224,           # Chiều rộng ảnh đầu vào cho mô hình AI
    "height": 224,          # Chiều cao ảnh đầu vào cho mô hình AI
    "capture_width": 1280,   # Chiều rộng ảnh gốc thu từ CSI camera
    "capture_height": 720,  # Chiều cao ảnh gốc thu từ CSI camera
    "capture_fps": 60,      # Tốc độ khung hình (60 FPS cho IMX219 1280x720)
    "flip_method": 0,       # Xoay ảnh nếu camera bị ngược (0, 1, 2, 3)
}

# ==========================================
# 2. CẤU HÌNH TIỀN XỬ LÝ ẢNH (PREPROCESSING)
# ==========================================
PREPROCESS_CONFIG = {
    # Vùng quan tâm ROI (Crop phần mặt đường):
    # - 0.45 - 0.48: Tối ưu cho MAX TỐC ĐỘ, giúp bẻ lái sát đầu cua, KHÔNG bị cắt cua băng qua lề
    # - 0.38: Nhìn quá xa, dễ bị đi thẳng cắt cua off-road khi chạy tốc độ cao
    "crop_top_ratio": 0.45,    
    "input_size": (224, 224),  # Kích thước ảnh đầu vào chuẩn ResNet
    "mean": [0.485, 0.456, 0.406], # Chuẩn hóa ImageNet
    "std": [0.229, 0.224, 0.225],
}

# ==========================================
# 3. CẤU HÌNH XE JETRACER (HARDWARE GAINS)
# ==========================================
# Cần căn chỉnh (Calibrate) các tham số này trên thực tế xe của bạn
JETRACER_CONFIG = {
    "steering_gain": -0.9,     # Đã giảm biên độ để tránh kẹt cơ khí
    "steering_offset": 0.0,    # Điều chỉnh offset nếu xe bị xỉa lái khi đi thẳng
    "throttle_gain": 0.80,     # Tốc độ an toàn (80% công suất). Tránh để > 1.0 có thể gây hỏng ESC/Motor
}

# ==========================================
# 4. BỘ ĐIỀU KHIỂN GÓC LÁI (PID CONTROLLER)
# ==========================================
# Sai số e(t) = target_x - center_x (trong khoảng -1.0 đến 1.0)
PID_CONFIG = {
    "Kp": 2.50,    # Tăng độ nhạy (phản ứng gắt hơn khi lệch tâm)
    "Ki": 0.00,    # Tích phân (Integral)
    "Kd": 0.50,    # Giảm rung lắc khi trả thẳng
    "output_limits": (-1.0, 1.0), # Giới hạn góc lái đầu ra
}

# ==========================================
# 5. CHIẾN LƯỢC TỐC ĐỘ LINH HOẠT (DYNAMIC THROTTLE)
# ==========================================
THROTTLE_CONFIG = {
    "base_throttle": 0.80,      # Ga mặc định khi chạy đường thẳng (80%)
    "max_throttle": 0.80,       # Ga tối đa: 80% (an toàn không bị văng)
    "min_throttle": 0.45,       # Ga tối thiểu khi vào cua: 45% (giúp xe bám cua không bị bay ra ngoài)
    "sharp_turn_threshold": 0.20, # Nhận diện cua gấp
}

# ==========================================
# 6. CẤU HÌNH MÔ HÌNH AI & TENSORRT
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 📌 BỘ LỰA CHỌN MÔ HÌNH (Mặc định chọn Preset 1):
SELECTED_MODEL_INDEX = 1

MODEL_PRESETS = {
    1: {
        "name": "ResNet18 | Crop 45% | Augmentation (Flip + ColorJitter + Blur) | Loss SmoothL1",
        "features": "ResNet18 + Crop ROI 45% + Augmentation (Flip Data + ColorJitter + Gaussian Blur) + Loss SmoothL1",
        "use_case": "Thi đấu thực tế trên sa bàn có cua gấp, góc cua sát lề & ánh sáng biến đổi (FPS cao)",
        "pth_path": os.path.join(BASE_DIR, "models", "model_combo_4ideas.pth"),
        "trt_path": os.path.join(BASE_DIR, "models", "model_combo_4ideas_trt.pth"),
        "backbone": "resnet18",
    },
    2: {
        "name": "ResNet18 | Crop 50% | No Augmentation | Loss MSE (Baseline)",
        "features": "ResNet18 + Crop ROI 50% + Không Augmentation + Loss MSE standard",
        "use_case": "Kiểm thử baseline chuẩn, sa bàn đơn giản & ánh sáng cố định",
        "pth_path": os.path.join(BASE_DIR, "models", "model_basic_crop50.pth"),
        "trt_path": os.path.join(BASE_DIR, "models", "model_basic_crop50_trt.pth"),
        "backbone": "resnet18",
    },
    3: {
        "name": "ResNet34 | Crop 45% | Augmentation (Flip + ColorJitter + Blur) | Loss SmoothL1",
        "features": "ResNet34 + Crop ROI 45% + Augmentation (Flip Data + ColorJitter + Gaussian Blur) + Loss SmoothL1",
        "use_case": "Cần màng sâu ResNet34 trích xuất đặc trưng hình ảnh sa bàn phức tạp",
        "pth_path": os.path.join(BASE_DIR, "models", "model_resnet34_combo.pth"),
        "trt_path": os.path.join(BASE_DIR, "models", "model_resnet34_combo_trt.pth"),
        "backbone": "resnet34",
    },
    4: {
        "name": "ResNet34 | Crop 45% | Augmentation 4 ý tưởng | Train 60 Epochs (LR 5e-4)",
        "features": "ResNet34 + Crop ROI 45% + Augmentation 4 ý tưởng + Train 60 Epochs (LR 5e-4)",
        "use_case": "Sa bàn cực kỳ phức tạp và cần độ chính xác dự đoán cao sau 60 lượt train",
        "pth_path": os.path.join(BASE_DIR, "models", "model_resnet34_combo4ideas_crop45_lr5e4_ep60.pth"),
        "trt_path": os.path.join(BASE_DIR, "models", "model_resnet34_combo4ideas_ep60_trt.pth"),
        "backbone": "resnet34",
    },
    5: {
        "name": "MobileNetV3 Small | Crop ROI | Loss SmoothL1",
        "features": "MobileNetV3-Small + Crop ROI + Loss SmoothL1",
        "use_case": "Phần cứng Jetson đời thấp hoặc khi muốn tối ưu siêu nhẹ, tốn ít dung lượng RAM/GPU",
        "pth_path": os.path.join(BASE_DIR, "models", "model_mobilenetv3_smooth.pth"),
        "trt_path": os.path.join(BASE_DIR, "models", "model_mobilenetv3_smooth_trt.pth"),
        "backbone": "mobilenetv3",
    },
    6: {
        "name": "EfficientNet-B0 | Crop 45% | Augmentation 4 ý tưởng | Cosine LR",
        "features": "EfficientNet-B0 + Crop ROI 45% + Augmentation 4 ý tưởng + SmoothL1 Loss",
        "use_case": "Kiến trúc EfficientNet-B0 tối ưu tham số với tỉ lệ độ chính xác / dung lượng xuất sắc",
        "pth_path": os.path.join(BASE_DIR, "models", "model_effb0_combo4ideas_crop45_cosine_ep50.pth"),
        "trt_path": os.path.join(BASE_DIR, "models", "model_effb0_combo4ideas_trt.pth"),
        "backbone": "efficientnet_b0",
    },
    7: {
        "name": "MobileNetV2 | Hard Corner Mining 2.5x | Crop 45%",
        "features": "MobileNetV2 + Crop ROI 45% + Hard Corner Mining 2.5x + Loss SmoothL1",
        "use_case": "Tối ưu góc cua gắt ở tốc độ cao không bị lấn lề + FPS siêu cao trên Jetson Nano",
        "pth_path": os.path.join(BASE_DIR, "models", "model_mobilenetv2_hardcorner2.5_crop45_ep30.pth"),
        "trt_path": os.path.join(BASE_DIR, "models", "model_mobilenetv2_hardcorner_trt.pth"),
        "backbone": "mobilenetv2",
    },
    8: {
        "name": "ShuffleNetV2 (1.0x) | Random Cutout Augmentation | Crop 45%",
        "features": "ShuffleNetV2 1.0x + Crop ROI 45% + Random Cutout Augmentation + Loss SmoothL1",
        "use_case": "Chống nhiễu sa bàn khi có vệt bóng râm, vết bẩn mặt đường + Latency nhúng cực thấp",
        "pth_path": os.path.join(BASE_DIR, "models", "model_shufflenetv2_cutout_crop45_ep30.pth"),
        "trt_path": os.path.join(BASE_DIR, "models", "model_shufflenetv2_cutout_trt.pth"),
        "backbone": "shufflenetv2",
    },
    9: {
        "name": "ConvNeXt-Tiny | Cosine Annealing Restarts | Crop 45%",
        "features": "ConvNeXt-Tiny + Crop ROI 45% + Cosine Annealing Restarts LR + Loss SmoothL1",
        "use_case": "Mô hình CNN thế hệ mới trích xuất đặc trưng cực sâu cho sa bàn phức tạp",
        "pth_path": os.path.join(BASE_DIR, "models", "model_convnext_cosine_crop45_ep30.pth"),
        "trt_path": os.path.join(BASE_DIR, "models", "model_convnext_cosine_trt.pth"),
        "backbone": "convnext_tiny",
    }
}

def get_model_config(selected_index=None):
    if selected_index is None:
        selected_index = SELECTED_MODEL_INDEX
    preset = MODEL_PRESETS.get(selected_index, MODEL_PRESETS[1])
    return {
        "index": selected_index,
        "name": preset["name"],
        "features": preset["features"],
        "use_case": preset["use_case"],
        "pth_path": preset["pth_path"],
        "use_tensorrt": True,
        "trt_path": preset["trt_path"],
        "backbone": preset["backbone"],
    }

def select_model_interactive(cli_args=None):
    """
    Hiển thị menu chọn mô hình AI tương tác trên Terminal
    hoặc nhận dạng tham số dòng lệnh (e.g. python main.py 3 hoặc python main.py --model=3).
    """
    import sys
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass

    args_to_check = cli_args if cli_args is not None else sys.argv[1:]

    for arg in args_to_check:
        if str(arg).isdigit() and int(arg) in MODEL_PRESETS:
            idx = int(arg)
            print(f"\n[CLI] Đã chọn nhanh Mô hình [{idx}] từ tham số dòng lệnh.")
            return get_model_config(idx)
        elif str(arg).startswith("--model="):
            try:
                idx = int(str(arg).split("=")[1])
                if idx in MODEL_PRESETS:
                    print(f"\n[CLI] Đã chọn nhanh Mô hình [{idx}] từ tham số dòng lệnh.")
                    return get_model_config(idx)
            except ValueError:
                pass

    default_idx = SELECTED_MODEL_INDEX
    print("\n" + "=" * 75)
    print(" MENU CHỌN MÔ HÌNH AI JETRACER (SELECT MODEL TO RUN)")
    print("=" * 75)
    for idx, preset in MODEL_PRESETS.items():
        exists_str = " (Sẵn sàng)" if os.path.exists(preset["pth_path"]) else " (Chưa có file weights)"
        default_mark = f" [Mặc định]" if idx == default_idx else ""
        print(f"  [{idx}] {preset['name']}{exists_str}{default_mark}")
        print(f"      • Thành phần: {preset['features']}")
        print(f"      • Dùng khi: {preset['use_case']}\n")
    print("-" * 75)

    try:
        choice = input(f"-> Chọn số mô hình (1-{len(MODEL_PRESETS)}, nhấn Enter chọn mặc định [{default_idx}]): ").strip()
        if choice.isdigit() and int(choice) in MODEL_PRESETS:
            selected_idx = int(choice)
        else:
            selected_idx = default_idx
    except (KeyboardInterrupt, EOFError):
        print(f"\n[INFO] Đã tự động chọn Mô hình mặc định [{default_idx}]")
        selected_idx = default_idx

    selected_cfg = get_model_config(selected_idx)
    print(f"[SUCCESS] ĐÃ CHỌN MÔ HÌNH [{selected_idx}]: {selected_cfg['name']}")
    print(f"  • Thành phần: {selected_cfg['features']}")
    print(f"  • Dùng khi: {selected_cfg['use_case']}")
    print("=" * 75 + "\n")
    return selected_cfg

# Lấy cấu hình mặc định
MODEL_CONFIG = get_model_config(SELECTED_MODEL_INDEX)


