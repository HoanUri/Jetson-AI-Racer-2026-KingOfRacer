"""
Script Huấn luyện Mô hình YOLOv8 cho Bài thi JetRacer Smart City Challenge 2026.
Cú pháp chạy:
    python scripts/train_yolo.py --data config/smart_city_dataset.yaml --epochs 50 --imgsz 640
"""

import argparse
import sys
import shutil
from pathlib import Path

# Đảm bảo UTF-8 Encoding cho stdout trên Windows Terminal
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Thêm thư mục gốc vào PYTHONPATH
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import MODEL_DIR


def train_model(data_yaml: str, epochs: int, batch_size: int, imgsz: int, model_type: str):
    print("=" * 70)
    print(" BAC TAP HUAN LUYEN MO HINH YOLOV8 SMART CITY ")
    print("=" * 70)
    
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[LỖI] Chưa cài đặt thư viện ultralytics. Vui lòng chạy: pip install ultralytics")
        sys.exit(1)

    print(f"Cấu hình Training:")
    print(f" - Dataset Config : {data_yaml}")
    print(f" - Khởi tạo Base   : {model_type}")
    print(f" - Số Epochs      : {epochs}")
    print(f" - Batch Size     : {batch_size}")
    print(f" - Kích thước ảnh : {imgsz}x{imgsz}")
    print("-" * 70)

    # Khởi tạo mô hình YOLOv8 Nano (gọn nhẹ nhất cho Jetson)
    model = YOLO(model_type)

    # Bắt đầu quá trình huấn luyện
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch_size,
        imgsz=imgsz,
        project="runs/detect",
        name="smart_city_train",
        exist_ok=True,
        pretrained=True,
        optimizer="SGD",
        lr0=0.01,
        device=0 if shutil.which("nvidia-smi") else "cpu"
    )

    # Lấy đường dẫn file best.pt vừa train xong
    trained_best_path = Path("runs/detect/smart_city_train/weights/best.pt")
    target_path = MODEL_DIR / "yolov8n.pt"

    if trained_best_path.exists():
        shutil.copy(trained_best_path, target_path)
        print("\n" + "=" * 70)
        print(f" HUAN LUYEN THANH CONG! ")
        print(f" File trọng số tối ưu đã được tự động copy vào: {target_path}")
        print(" BƯỚC TIẾP THEO: Chạy export mô hình sang TensorRT bằng lệnh:")
        print("     python scripts/export_yolo_tensorrt.py --weights models/yolov8n.pt")
        print("=" * 70)
    else:
        print(f"\n[CẢNH BÁO] Không tìm thấy file {trained_best_path}. Vui lòng kiểm tra lại thư mục runs/detect.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình YOLOv8 Smart City")
    parser.add_argument("--data", type=str, default="config/smart_city_dataset.yaml", help="Đường dẫn tới file config dataset.yaml")
    parser.add_argument("--epochs", type=int, default=50, help="Số lượng epoch huấn luyện (mặc định 50)")
    parser.add_argument("--batch", type=int, default=16, help="Kích thước batch size (mặc định 16)")
    parser.add_argument("--imgsz", type=int, default=640, help="Kích thước ảnh đầu vào (mặc định 640)")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Mô hình base (mặc định yolov8n.pt)")

    args = parser.parse_args()
    train_model(args.data, args.epochs, args.batch, args.imgsz, args.model)
