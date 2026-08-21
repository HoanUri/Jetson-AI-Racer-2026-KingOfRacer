"""
Script trích xuất ảnh (Extract Frames) từ Video trong dataset/raw_videos/
Cú pháp sử dụng:
    python scripts/extract_frames.py --step 10

Các tham số:
    --step : Khoảng cách frame trích xuất (mặc định 10 -> với video 30fps sẽ lấy ~3 ảnh/giây)
    --video: Trích xuất 1 video cụ thể (nếu không truyền sẽ trích xuất tất cả video trong dataset/raw_videos)
"""

import os
import sys
import argparse
import cv2
from pathlib import Path

# Đảm bảo UTF-8 Encoding cho stdout trên Windows Terminal
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_VID_DIR = BASE_DIR / "dataset" / "raw_videos"
RAW_DIR = BASE_DIR / "dataset" / "raw"

RAW_DIR.mkdir(parents=True, exist_ok=True)


def extract_frames(step: int = 10, target_video: str = None):
    print("=" * 70)
    print(" 🎬 TRÍCH XUẤT ẢNH TỪ VIDEO (EXTRACT FRAMES FOR DATASET) ")
    print("=" * 70)

    if target_video:
        video_files = [Path(target_video)]
    else:
        video_extensions = {".mp4", ".avi", ".mov", ".mkv"}
        video_files = [f for f in RAW_VID_DIR.iterdir() if f.suffix.lower() in video_extensions]

    if not video_files:
        print(f"[THÔNG BÁO] Không tìm thấy video nào trong: {RAW_VID_DIR}")
        print("👉 Hãy dán các file video (.mp4) vào thư mục: dataset/raw_videos/")
        return

    total_extracted = 0

    for vid_path in video_files:
        if not vid_path.exists():
            print(f"❌ Không tìm thấy file: {vid_path}")
            continue

        cap = cv2.VideoCapture(str(vid_path))
        if not cap.isOpened():
            print(f"❌ Không thể mở video: {vid_path.name}")
            continue

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        print(f"\n🎥 Đang xử lý Video: {vid_path.name} ({total_frames} frames, {fps:.1f} FPS)")

        frame_idx = 0
        saved_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % step == 0:
                img_name = f"{vid_path.stem}_f{frame_idx:05d}.jpg"
                save_path = RAW_DIR / img_name
                cv2.imwrite(str(save_path), frame)
                saved_count += 1
                total_extracted += 1

            frame_idx += 1

        cap.release()
        print(f"   ✅ Trích xuất thành công {saved_count} ảnh vào {RAW_DIR}")

    print("\n" + "=" * 70)
    print(f"🎉 TỔNG CỘNG ĐÃ TRÍCH XUẤT: {total_extracted} ẢNH VÀO {RAW_DIR}")
    print("=" * 70)
    print("👉 BƯỚC TIẾP THEO:")
    print(" 1. Tải thư mục ảnh 'dataset/raw/' lên Roboflow.com hoặc dùng LabelImg để DÁN NHÃN (Labeling).")
    print(" 2. Sau khi dán nhãn xong, tải/copy tất cả ảnh (.jpg) và file nhãn (.txt) vào lại 'dataset/raw/'.")
    print(" 3. Chạy lệnh chia tập tự động: python scripts/split_dataset.py")
    print(" 4. Tiến hành huấn luyện mô hình: python scripts/train_yolo.py")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trích xuất khung hình từ video sa bàn")
    parser.add_argument("--step", type=int, default=10, help="Lấy 1 ảnh sau mỗi N frame (mặc định: 10)")
    parser.add_argument("--video", type=str, default=None, help="Đường dẫn file video cụ thể")

    args = parser.parse_args()
    extract_frames(step=args.step, target_video=args.video)
