# -*- coding: utf-8 -*-
"""
SCRIPT ĐÁNH GIÁ & SO SÁNH OFFLINE DÙNG BỘ DỮ LIỆU ĐÃ CÓ (MODEL EVALUATOR)
Tính toán chỉ số MSE, MAE (Sai số góc lái), Max Error và thời gian suy luận (Inference Speed)
cho toàn bộ các mô hình trong thư mục /models.
Hỗ trợ chọn chế độ đánh giá tương tác (1,000 ảnh ngẫu nhiên hoặc Toàn bộ 8,503 ảnh).
"""

import os
import sys
import glob
import time
import torch
import argparse
import numpy as np
from torch.utils.data import DataLoader, Subset
import torchvision.transforms as transforms

import warnings
warnings.filterwarnings("ignore")

# Thêm đường dẫn thư mục gốc vào sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import config
from scripts.train import RoadXYDataset
from utils.trt_helper import load_pytorch_model

def infer_backbone_from_filename(filename):
    """
    Suy luận kiến trúc backbone từ tên file weights .pth
    """
    fn = filename.lower()
    if "convnext" in fn:
        return "convnext_tiny"
    elif "mobilenetv2" in fn:
        return "mobilenetv2"
    elif "mobilenetv3" in fn:
        return "mobilenetv3"
    elif "shufflenet" in fn:
        return "shufflenetv2"
    elif "effb0" in fn or "efficientnet" in fn:
        return "efficientnet_b0"
    elif "squeezenet" in fn:
        return "squeezenet"
    elif "resnet34" in fn:
        return "resnet34"
    else:
        return "resnet18"

def select_sample_mode_interactive():
    """
    Hiển thị menu tương tác cho phép người dùng chủ động lựa chọn:
    [1] Đánh giá nhanh 1,000 ảnh ngẫu nhiên (~1 phút)
    [2] Đánh giá TOÀN BỘ 8,503 ảnh sa bàn
    [3] Tùy chỉnh số lượng mẫu ảnh
    """
    # Nếu người dùng truyền tham số dòng lệnh --max-samples thì dùng ngay
    for arg in sys.argv[1:]:
        if str(arg).startswith("--max-samples="):
            try:
                return int(str(arg).split("=")[1])
            except ValueError:
                pass
        elif str(arg).isdigit():
            return int(arg)

    print("\n" + "=" * 80, flush=True)
    print(" 🎯 MENU CHỌN CHẾ ĐỘ ĐÁNH GIÁ MÔ HÌNH (SELECT EVALUATION MODE)", flush=True)
    print("=" * 80, flush=True)
    print("  [1] Đánh giá NHA NH 1,000 mẫu ngẫu nhiên đại diện (~1 phút) [Mặc định]", flush=True)
    print("  [2] Đánh giá CHI TIẾT TOÀN BỘ (Tất cả 8,503 ảnh sa bàn)", flush=True)
    print("  [3] Tùy chỉnh số lượng mẫu ảnh muốn đánh giá", flush=True)
    print("-" * 80, flush=True)

    try:
        choice = input("-> Chọn chế độ đánh giá (1/2/3, bấm Enter chọn mặc định [1]): ").strip()
        if choice == "2":
            print("[INFO] 🚀 Đã chọn chế độ đánh giá CHI TIẾT TOÀN BỘ dữ liệu!\n", flush=True)
            return 0  # 0 nghĩa là đánh giá toàn bộ ảnh
        elif choice == "3":
            custom_n = input("   --> Nhập số lượng ảnh muốn đánh giá (VD: 500): ").strip()
            if custom_n.isdigit() and int(custom_n) > 0:
                val = int(custom_n)
                print(f"[INFO] 🚀 Đã chọn đánh giá trên {val} mẫu ảnh!\n", flush=True)
                return val
            else:
                print("[WARNING] Số không hợp lệ, tự động chọn mặc định 1,000 ảnh.\n", flush=True)
                return 1000
        else:
            print("[INFO] 🚀 Đã chọn chế độ đánh giá NHANH 1,000 ảnh đại diện!\n", flush=True)
            return 1000
    except (KeyboardInterrupt, EOFError):
        print("\n[INFO] Tự động chọn mặc định đánh giá 1,000 ảnh đại diện.\n", flush=True)
        return 1000

def evaluate_models(max_samples=None):
    if max_samples is None:
        max_samples = select_sample_mode_interactive()

    dataset_dir = os.path.join(BASE_DIR, "dataset")
    models_dir = os.path.join(BASE_DIR, "models")
    crop_ratio = config.PREPROCESS_CONFIG.get("crop_top_ratio", 0.45)
    
    print("\n" + "=" * 90, flush=True)
    print(" 📊 BẮT ĐẦU ĐÁNH GIÁ & CHẤM ĐIỂM HỌC TẬP OFFLINE CÁC MÔ HÌNH AI", flush=True)
    print("=" * 90, flush=True)
    print(f"📂 Thư mục dữ liệu: {dataset_dir}", flush=True)
    print(f"✂️ Crop ROI Top Ratio: {crop_ratio}", flush=True)

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.PREPROCESS_CONFIG["mean"], std=config.PREPROCESS_CONFIG["std"])
    ])

    try:
        full_dataset = RoadXYDataset(dataset_dir, transform=val_transform, crop_top_ratio=crop_ratio, augment_flip=False)
    except Exception as e:
        print(f"[ERROR] Không thể nạp dataset: {e}", flush=True)
        return

    total_samples = len(full_dataset)
    if total_samples == 0:
        print("[ERROR] Không tìm thấy dữ liệu ảnh sa bàn trong thư mục dataset.", flush=True)
        return

    # Xử lý chọn mẫu đánh giá
    if max_samples > 0 and total_samples > max_samples:
        np.random.seed(42) # Cố định seed cho kết quả nhất quán
        sample_indices = np.random.choice(total_samples, max_samples, replace=False)
        eval_dataset = Subset(full_dataset, sample_indices)
        print(f"⚡ [CHẾ ĐỘ NHANH] Lấy ngẫu nhiên {max_samples}/{total_samples} mẫu đại diện để đánh giá.", flush=True)
    else:
        eval_dataset = full_dataset
        print(f"✅ [CHẾ ĐỘ TOÀN BỘ] Đánh giá toàn bộ {total_samples} mẫu ảnh sa bàn thực tế.", flush=True)

    eval_samples_count = len(eval_dataset)
    num_workers = 0 if os.name == 'nt' else 2
    eval_loader = DataLoader(eval_dataset, batch_size=64, shuffle=False, num_workers=num_workers)

    print("-" * 90, flush=True)

    # Lấy danh sách tất cả các file .pth trong thư mục models/
    pth_files = glob.glob(os.path.join(models_dir, "*.pth"))
    if not pth_files:
        print(f"[ERROR] Không tìm thấy file weights .pth nào trong: {models_dir}", flush=True)
        return

    print(f"🔍 Tìm thấy {len(pth_files)} mô hình .pth để chấm điểm.", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []

    for idx, pth_path in enumerate(pth_files, 1):
        filename = os.path.basename(pth_path)
        backbone = infer_backbone_from_filename(filename)
        file_size_mb = os.path.getsize(pth_path) / (1024 * 1024)

        print(f"\n[{idx}/{len(pth_files)}] 🧪 Kiểm tra: {filename} (Backbone: {backbone.upper()} | {file_size_mb:.1f} MB)...", flush=True)
        
        try:
            model = load_pytorch_model(pth_path, backbone=backbone, device=str(device))
            model.eval()
        except Exception as e:
            print(f"❌ Lỗi khi nạp model {filename}: {e}", flush=True)
            continue

        all_preds = []
        all_labels = []
        start_time = time.time()
        
        with torch.no_grad():
            for images, labels in eval_loader:
                images = images.to(device)
                outputs = model(images).cpu().numpy()
                all_preds.append(outputs)
                all_labels.append(labels.numpy())
                
        elapsed = time.time() - start_time
        avg_infer_ms = (elapsed / eval_samples_count) * 1000.0

        preds = np.vstack(all_preds)
        gt_targets = np.vstack(all_labels)

        # Tính toán các chỉ số sai số
        diff = preds - gt_targets
        diff_x = diff[:, 0] # Sai số góc bẻ lái Steering X

        mae_x = np.mean(np.abs(diff_x))
        mse_total = np.mean(diff ** 2)
        
        # Độ chính xác góc lái (Tỷ lệ dự đoán đúng trong khoảng sai số cho phép ±0.10)
        accurate_turn_rate = np.mean(np.abs(diff_x) <= 0.10) * 100.0

        # Phân tích sai số theo Khúc cua gấp (|gt_x| > 0.15) vs Đường thẳng (|gt_x| <= 0.15)
        sharp_turns_mask = np.abs(gt_targets[:, 0]) > 0.15
        if np.sum(sharp_turns_mask) > 0:
            mae_x_curves = np.mean(np.abs(diff_x[sharp_turns_mask]))
        else:
            mae_x_curves = 0.0

        print(f"   -> MAE Steering X: {mae_x:.4f} | Accuracy (±0.10): {accurate_turn_rate:.1f}% | Infer: {avg_infer_ms:.2f} ms/ảnh", flush=True)

        results.append({
            "filename": filename,
            "backbone": backbone,
            "size_mb": file_size_mb,
            "mse": mse_total,
            "mae_x": mae_x,
            "mae_x_curves": mae_x_curves,
            "acc_rate": accurate_turn_rate,
            "infer_ms": avg_infer_ms
        })

    if not results:
        print("\n[ERROR] Không có mô hình nào được đánh giá thành công.", flush=True)
        return

    # Sắp xếp kết quả theo MAE Steering (Sai số góc lái nhỏ nhất xếp đầu)
    results.sort(key=lambda r: r["mae_x"])

    print("\n" + "=" * 95, flush=True)
    print(" 🏆 BẢNG XẾP HẠNG VÀ BÁO CÁO KẾT QUẢ ĐÁNH GIÁ TẤT CẢ MÔ HÌNH AI", flush=True)
    print("=" * 95, flush=True)
    header = f"{'HẠNG':<5} | {'TÊN FILE WEIGHTS':<45} | {'BACKBONE':<13} | {'MAE STEER(X)':<12} | {'ĐỘ CHÍNH XÁC':<11} | {'DUNG LƯỢNG'}"
    print(header, flush=True)
    print("-" * 95, flush=True)

    for rank, r in enumerate(results, 1):
        medal = "🥇" if rank == 1 else ("🥈" if rank == 2 else ("🥉" if rank == 3 else "  "))
        line = f" {rank:<3} {medal} | {r['filename']:<45} | {r['backbone']:<13} | {r['mae_x']:<12.4f} | {r['acc_rate']:<10.1f}% | {r['size_mb']:.1f} MB"
        print(line, flush=True)

    print("=" * 95, flush=True)
    
    best = results[0]
    print(f"\n🎉 MÔ HÌNH XUẤT SẮC NHẤT NÊN DÙNG NGÀY MAI: {best['filename']}", flush=True)
    print(f"   • Kiến trúc Backbone: {best['backbone'].upper()}", flush=True)
    print(f"   • Sai số góc lái trung bình (MAE X): {best['mae_x']:.4f} (rất nhỏ, lái cực mượt)", flush=True)
    print(f"   • Sai số khi vào cua gấp: {best['mae_x_curves']:.4f}", flush=True)
    print(f"   • Tỷ lệ bẻ lái chính xác (Tolerance ±0.10): {best['acc_rate']:.1f}%", flush=True)
    print(f"   • Tốc độ xử lý CPU: ~{best['infer_ms']:.2f} ms/ảnh ({1000.0/best['infer_ms']:.1f} FPS)\n", flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Danh gia cac mo hinh AI cho JetRacer")
    parser.add_argument("--max-samples", type=int, default=None, help="So luong mau anh toi da de danh gia (Chon 0 de danh gia het ca 8503 anh)")
    args = parser.parse_args()

    evaluate_models(max_samples=args.max_samples)
