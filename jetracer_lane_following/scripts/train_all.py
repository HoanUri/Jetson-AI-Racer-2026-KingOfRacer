# -*- coding: utf-8 -*-
"""
Script Huấn luyện Tự động Toàn bộ các Mô hình AI (Batch Training All Models) cho xe JetRacer.
"""

import os
import sys
import time
import argparse
import datetime

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from scripts.train import train_model
import config

def main():
    parser = argparse.ArgumentParser(description="Huấn luyện toàn bộ các mô hình AI cho xe JetRacer")
    parser.add_argument("--epochs", type=int, default=15, help="Số epochs huấn luyện cho mỗi mô hình")
    parser.add_argument("--batch-size", type=int, default=32, help="Kích thước batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    args = parser.parse_args()

    dataset_dir = os.path.join(BASE_DIR, "dataset")

    models_to_train = [
        # (name, backbone, crop_ratio, mode, output_path)
        ("ResNet18 Combo 4 Ideas", "resnet18", 0.45, "combo", os.path.join(BASE_DIR, "models", "model_resnet18_combo4ideas_crop45.pth")),
        ("ResNet18 Basic Crop50", "resnet18", 0.50, "basic", os.path.join(BASE_DIR, "models", "model_resnet18_basic_crop50.pth")),
        ("ResNet34 Combo 4 Ideas", "resnet34", 0.45, "combo", os.path.join(BASE_DIR, "models", "model_resnet34_combo4ideas_crop45.pth")),
        ("MobileNetV3 Small SmoothL1", "mobilenetv3", 0.45, "combo", os.path.join(BASE_DIR, "models", "model_mobilenetv3_smooth_crop45.pth")),
        ("EfficientNet-B0 Cosine", "efficientnet_b0", 0.45, "combo", os.path.join(BASE_DIR, "models", "model_effb0_combo4ideas_crop45_cosine.pth")),
        ("MobileNetV2 Combo 4 Ideas", "mobilenetv2", 0.45, "combo", os.path.join(BASE_DIR, "models", "model_mobilenetv2_combo4ideas_crop45.pth")),
        ("ShuffleNetV2 Combo 4 Ideas", "shufflenetv2", 0.45, "combo", os.path.join(BASE_DIR, "models", "model_shufflenetv2_combo4ideas_crop45.pth")),
        ("SqueezeNet Combo 4 Ideas", "squeezenet", 0.45, "combo", os.path.join(BASE_DIR, "models", "model_squeezenet_combo4ideas_crop45.pth")),
    ]

    print("=" * 80)
    print(f"🚀 BẮT ĐẦU HUẤN LUYỆN BẠCH KIM (TRAIN ALL {len(models_to_train)} MODELS)")
    print(f"• Thư mục Dataset: {dataset_dir}")
    print(f"• Epochs mỗi mô hình: {args.epochs}")
    print(f"• Batch size: {args.batch_size}")
    print("=" * 80 + "\n")

    summary_results = []
    start_total_time = time.time()

    for idx, (display_name, backbone, crop_ratio, mode, out_path) in enumerate(models_to_train, 1):
        print(f"\n[{idx}/{len(models_to_train)}] >>> HUẤN LUYỆN MÔ HÌNH: {display_name} (Backbone: {backbone}) <<<")
        start_time = time.time()
        try:
            train_model(
                dataset_dir=dataset_dir,
                output_model_path=out_path,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                backbone=backbone,
                crop_ratio=crop_ratio,
                mode=mode
            )
            duration = time.time() - start_time
            file_exists = os.path.exists(out_path)
            file_size_mb = os.path.getsize(out_path) / (1024 * 1024) if file_exists else 0.0
            status = f"✅ Thành công ({file_size_mb:.1f} MB)" if file_exists else "❌ Lỗi file"
        except Exception as e:
            duration = time.time() - start_time
            status = f"❌ Lỗi: {str(e)}"

        summary_results.append({
            "name": display_name,
            "backbone": backbone,
            "duration": f"{duration:.1f}s",
            "status": status,
            "path": out_path
        })

    total_time = time.time() - start_total_time

    print("\n" + "=" * 80)
    print("🏆 BẢNG TỔNG HỢP KẾT QUẢ HUẤN LUYỆN TOÀN BỘ MÔ HÌNH")
    print("=" * 80)
    print(f"{'STT':<4} | {'Tên Mô Hình':<25} | {'Backbone':<15} | {'Thời gian':<10} | {'Trạng thái'}")
    print("-" * 80)
    for idx, res in enumerate(summary_results, 1):
        print(f"{idx:<4} | {res['name']:<25} | {res['backbone']:<15} | {res['duration']:<10} | {res['status']}")
    print("=" * 80)
    print(f"⏱️ Tổng thời gian hoàn thành: {total_time/60:.2f} phút")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    main()
