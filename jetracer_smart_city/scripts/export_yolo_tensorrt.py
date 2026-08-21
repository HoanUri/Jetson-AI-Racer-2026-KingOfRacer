"""
Script chuyển đổi mô hình: Chuyển YOLOv8 PyTorch (.pt) -> ONNX -> TensorRT FP16 Engine (.engine).
Cú pháp:
    python scripts/export_yolo_tensorrt.py --weights models/yolov8n.pt --half
"""

import argparse
import sys
from pathlib import Path

# Thêm thư mục gốc vào PYTHONPATH
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import DEFAULT_PT_PATH, DEFAULT_ENGINE_PATH, INPUT_WIDTH, INPUT_HEIGHT


def export_tensorrt(weights_path: str, engine_path: str, half: bool = True):
    print(f"=== [Model Export] Bắt đầu convert {weights_path} sang TensorRT Engine ({engine_path}) ===")
    
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[LỖI] Yêu cầu thư viện ultralytics. Cài đặt qua: pip install ultralytics")
        sys.exit(1)

    model = YOLO(weights_path)
    
    # Export sang TensorRT engine bằng API của Ultralytics
    print(f"Export với độ chính xác FP16 = {half}, Kích thước đầu vào = ({INPUT_WIDTH}, {INPUT_HEIGHT})...")
    
    exported_file = model.export(
        format="engine",
        imgsz=(INPUT_HEIGHT, INPUT_WIDTH),
        half=half,
        device=0,
        dynamic=False,
        simplify=True
    )
    
    print(f"=== [Xuất Mô Hình Thành Công] File TensorRT Engine tại: {exported_file} ===")
    return exported_file


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert mô hình YOLOv8 sang TensorRT Engine")
    parser.add_argument("--weights", type=str, default="yolov8n.pt", help="Đường dẫn file trọng số PyTorch .pt")
    parser.add_argument("--engine", type=str, default=DEFAULT_ENGINE_PATH, help="Đường dẫn file đầu ra .engine")
    parser.add_argument("--no-half", action="store_true", help="Tắt chế độ độ chính xác FP16")

    args = parser.parse_args()
    export_tensorrt(args.weights, args.engine, half=not args.no_half)
