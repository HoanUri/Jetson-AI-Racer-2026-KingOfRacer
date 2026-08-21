"""
Script tự động chia tập dữ liệu (Auto Train/Val Split) cho YOLOv8 Smart City.
Nếu bạn để tất cả ảnh (.jpg/.png) và file nhãn (.txt) vào thư mục:
    dataset/raw/
Script này sẽ tự động chia 80% vào train/ và 20% vào val/.
"""

import sys
import os
import random
import shutil
from pathlib import Path

# Đảm bảo UTF-8 Encoding cho stdout trên Windows Terminal
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "dataset" / "raw"
DATASET_DIR = BASE_DIR / "dataset" / "smart_city"

# Tạo thư mục raw nếu chưa có
RAW_DIR.mkdir(parents=True, exist_ok=True)

def split_dataset(val_ratio: float = 0.2):
    print("=" * 70)
    print(" TỰ ĐỘNG CHIA DATASET (TRAIN / VAL SPLIT) ")
    print("=" * 70)

    # Tìm tất cả file ảnh trong dataset/raw
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    all_images = [f for f in RAW_DIR.iterdir() if f.suffix.lower() in image_extensions]

    if len(all_images) == 0:
        print(f"[THÔNG BÁO] Chưa tìm thấy ảnh nào trong: {RAW_DIR}")
        print(f"👉 Hãy copy tất cả ảnh (.jpg) và file nhãn (.txt) dán vào thư mục: dataset/raw/")
        print("   Sau đó chạy lại lệnh: python scripts/split_dataset.py")
        return

    # Random xáo trộn và chia 80% train, 20% val
    random.seed(42)
    random.shuffle(all_images)

    val_count = int(len(all_images) * val_ratio)
    val_images = set(all_images[:val_count])
    train_images = set(all_images[val_count:])

    copied_train = 0
    copied_val = 0

    for img_path in all_images:
        label_path = img_path.with_suffix(".txt")
        
        is_val = img_path in val_images
        target_img_dir = DATASET_DIR / "images" / ("val" if is_val else "train")
        target_lbl_dir = DATASET_DIR / "labels" / ("val" if is_val else "train")

        target_img_dir.mkdir(parents=True, exist_ok=True)
        target_lbl_dir.mkdir(parents=True, exist_ok=True)

        # Copy file ảnh
        shutil.copy(img_path, target_img_dir / img_path.name)
        
        # Copy file nhãn tương ứng (nếu có)
        if label_path.exists():
            shutil.copy(label_path, target_lbl_dir / label_path.name)

        if is_val:
            copied_val += 1
        else:
            copied_train += 1

    print(f"=== [CHIA DATASET THÀNH CÔNG] ===")
    print(f" - Tổng số ảnh tìm thấy : {len(all_images)}")
    print(f" - Tập Huấn luyện (Train): {copied_train} ảnh (80%)")
    print(f" - Tập Kiểm thử (Val)   : {copied_val} ảnh (20%)")
    print("=" * 70)
    print(" BƯỚC TIẾP THEO: Bắt đầu train bằng lệnh:")
    print("     python scripts/train_yolo.py --epochs 50 --batch 16")
    print("=" * 70)


if __name__ == "__main__":
    split_dataset(val_ratio=0.2)
