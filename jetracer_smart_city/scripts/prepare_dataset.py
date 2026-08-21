"""
Script chuẩn bị cấu trúc thư mục Dataset cho YOLOv8 Smart City.
Tạo thư mục dataset chuẩn:
    dataset/smart_city/
    ├── images/
    │   ├── train/
    │   └── val/
    └── labels/
        ├── train/
        └── val/
"""

import sys
from pathlib import Path

# Đảm bảo UTF-8 stdout cho Windows
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset" / "smart_city"

dirs_to_create = [
    DATASET_DIR / "images" / "train",
    DATASET_DIR / "images" / "val",
    DATASET_DIR / "labels" / "train",
    DATASET_DIR / "labels" / "val",
]

for d in dirs_to_create:
    d.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print(" DA TAO CAU TRUC THU MUC DATASET CHUAN CHO YOLOV8 ")
print("=" * 70)
print(f"Thư mục Dataset tại: {DATASET_DIR}")
print("\n👉 BƯỚC TIẾP THEO:")
print(" 1. Copy ảnh huấn luyện (.jpg / .png) vào  : dataset/smart_city/images/train/")
print(" 2. Copy file nhãn tương ứng (.txt) vào     : dataset/smart_city/labels/train/")
print(" 3. Copy ảnh kiểm thử vào                 : dataset/smart_city/images/val/")
print(" 4. Copy file nhãn tương ứng vào          : dataset/smart_city/labels/val/")
print("=" * 70)
