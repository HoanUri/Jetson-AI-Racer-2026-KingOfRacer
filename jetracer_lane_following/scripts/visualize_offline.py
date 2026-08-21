# -*- coding: utf-8 -*-
"""
SCRIPT XEM TRỰC QUAN GÓC BẺ LÁI AI TRÊN MÁY TÍNH (OFFLINE VISUALIZER)
Hiển thị trực tiếp ảnh sa bàn, vẽ điểm nhãn chuẩn (🟢 Chấm Xanh) vs điểm AI dự đoán (🔴 Chấm Đỏ)
và đường định hướng lái. Hỗ trợ xem trực tiếp qua cửa sổ OpenCV kích thước lớn (Zoom HD 640x640).
"""

import os
import sys
import glob
import cv2
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import config
from utils.trt_helper import load_pytorch_model

def run_visualizer():
    dataset_dir = os.path.join(BASE_DIR, "dataset")
    output_dir = os.path.join(BASE_DIR, "visual_results")
    os.makedirs(output_dir, exist_ok=True)

    image_paths = sorted(glob.glob(os.path.join(dataset_dir, "*.jpg")) + glob.glob(os.path.join(dataset_dir, "*.png")))
    
    if not image_paths:
        print(f"[ERROR] Không tìm thấy ảnh trong thư mục: {dataset_dir}")
        return

    print("\n" + "=" * 70)
    print(" 👁️ CÔNG CỤ XEM TRỰC QUAN BẺ LÁI AI TRÊN MÁY TÍNH (OFFLINE VISUALIZER)")
    print("=" * 70)
    print(f"📂 Thư mục ảnh: {dataset_dir} ({len(image_paths)} ảnh)")
    print(f"📁 Thư mục kết quả lưu ảnh: {output_dir}")
    print("----------------------------------------------------------------------")
    print("🎮 ĐIỀU KHIỂN CỬA SỔ OPENCV HD (Khi xem cửa sổ màn hình):")
    print("   • [Space] / [N] : Xem ảnh tiếp theo")
    print("   • [P]           : Xem ảnh trước đó")
    print("   • [M]           : Đổi sang Mô hình AI tiếp theo (1 -> 2 -> 3...)")
    print("   • [C]           : Đổi Tỷ lệ Crop ROI (0.38 <-> 0.45 <-> 0.50)")
    print("   • [Q] / [ESC]   : Thoát")
    print("----------------------------------------------------------------------\n")

    selected_cfg = config.select_model_interactive()
    current_model_idx = selected_cfg["index"]
    crop_ratio = config.PREPROCESS_CONFIG.get("crop_top_ratio", 0.45)
    
    # Nạp mô hình đã chọn
    preset = config.MODEL_PRESETS[current_model_idx]
    print(f"[INFO] 🤖 Đang nạp mô hình: [{current_model_idx}] {preset['name']}...")
    model = load_pytorch_model(preset["pth_path"], backbone=preset["backbone"], device="cpu")
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.PREPROCESS_CONFIG["mean"], std=config.PREPROCESS_CONFIG["std"])
    ])

    img_idx = 0
    total_imgs = len(image_paths)

    # Tự động xuất 20 ảnh trực quan mẫu tiêu biểu vào thư mục visual_results
    print(f"[INFO] 📸 Đang tự động xuất 20 ảnh trực quan vào thư mục 'visual_results'...")
    sample_indices = np.linspace(0, total_imgs - 1, min(20, total_imgs), dtype=int)
    
    for count, s_idx in enumerate(sample_indices, 1):
        img_path = image_paths[s_idx]
        frame = cv2.imread(img_path)
        if frame is None:
            continue

        filename = os.path.basename(img_path)
        parts = filename.split("_")
        try:
            gt_x = float(parts[1])
            gt_y = float(parts[2])
            if gt_x > 1.0 or gt_x < -1.0: gt_x = (gt_x - 112.0) / 112.0
            if gt_y > 1.0 or gt_y < -1.0: gt_y = (gt_y - 112.0) / 112.0
        except Exception:
            gt_x, gt_y = 0.0, 0.0

        h, w = frame.shape[:2]
        top_cut = int(h * crop_ratio)

        # Preprocess Tensor
        pil_img = Image.fromarray(cv2.cvtColor(frame[top_cut:h, 0:w], cv2.COLOR_BGR2RGB))
        tensor_input = transform(pil_img).unsqueeze(0)

        with torch.no_grad():
            outputs = model(tensor_input).numpy()[0]
            pred_x, pred_y = float(outputs[0]), float(outputs[1])

        annotated = frame.copy()
        
        # Vẽ vạch cắt ROI Crop Top Ratio
        cv2.line(annotated, (0, top_cut), (w, top_cut), (255, 255, 0), 1)

        # Tọa độ Pixel chuẩn (Ground Truth 🟢)
        gt_px = int((gt_x / 2.0 + 0.5) * w)
        gt_py = int((gt_y / 2.0 + 0.5) * h)
        cv2.circle(annotated, (gt_px, gt_py), 6, (0, 255, 0), -1) # 🟢 Ground Truth

        # Tọa độ Pixel AI dự đoán (Pred 🔴)
        pred_px = int((pred_x / 2.0 + 0.5) * w)
        pred_py = int((pred_y / 2.0 + 0.5) * h)
        cv2.circle(annotated, (pred_px, pred_py), 6, (0, 0, 255), -1) # 🔴 AI Pred
        cv2.line(annotated, (w // 2, h), (pred_px, pred_py), (0, 0, 255), 2) # Tia hướng bẻ lái

        err_x = abs(pred_x - gt_x)
        out_path = os.path.join(output_dir, f"sample_{count:02d}_err_{err_x:.3f}.jpg")
        cv2.imwrite(out_path, annotated)

    print(f"✅ Đã xuất thành công 20 ảnh trực quan vào: {output_dir}\n")

    window_name = "JetRacer AI Visualizer (Press Space for Next | M to switch Model)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 720, 720) # Phóng to cửa sổ hiển thị lên 720x720

    has_display = True
    while has_display:
        img_path = image_paths[img_idx]
        frame = cv2.imread(img_path)
        if frame is None:
            img_idx = (img_idx + 1) % total_imgs
            continue

        filename = os.path.basename(img_path)
        parts = filename.split("_")
        try:
            gt_x = float(parts[1])
            gt_y = float(parts[2])
            if gt_x > 1.0 or gt_x < -1.0: gt_x = (gt_x - 112.0) / 112.0
            if gt_y > 1.0 or gt_y < -1.0: gt_y = (gt_y - 112.0) / 112.0
        except Exception:
            gt_x, gt_y = 0.0, 0.0

        h, w = frame.shape[:2]
        top_cut = int(h * crop_ratio)

        pil_img = Image.fromarray(cv2.cvtColor(frame[top_cut:h, 0:w], cv2.COLOR_BGR2RGB))
        tensor_input = transform(pil_img).unsqueeze(0)

        with torch.no_grad():
            outputs = model(tensor_input).numpy()[0]
            pred_x, pred_y = float(outputs[0]), float(outputs[1])

        annotated = frame.copy()
        cv2.line(annotated, (0, top_cut), (w, top_cut), (255, 255, 0), 2)
        
        gt_px = int((gt_x / 2.0 + 0.5) * w)
        gt_py = int((gt_y / 2.0 + 0.5) * h)
        cv2.circle(annotated, (gt_px, gt_py), 6, (0, 255, 0), -1)

        pred_px = int((pred_x / 2.0 + 0.5) * w)
        pred_py = int((pred_y / 2.0 + 0.5) * h)
        cv2.circle(annotated, (pred_px, pred_py), 6, (0, 0, 255), -1)
        cv2.line(annotated, (w // 2, h), (pred_px, pred_py), (0, 0, 255), 3)

        # Phóng to ảnh hiển thị lên 640x640 để xem rõ nét và hiển thị đầy đủ tên mô hình
        disp_w, disp_h = 640, 640
        resized_frame = cv2.resize(annotated, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR)

        err_x = abs(pred_x - gt_x)
        # Tạo bảng overlay đen ở trên cùng cao 110px
        overlay = resized_frame.copy()
        cv2.rectangle(overlay, (0, 0), (disp_w, 110), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.85, resized_frame, 0.15, 0, resized_frame)

        full_model_name = f"[{current_model_idx}/{len(config.MODEL_PRESETS)}] {preset['name']}"
        cv2.putText(resized_frame, f"[{img_idx+1}/{total_imgs}] {full_model_name}", (12, 25), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 2)
        
        cv2.putText(resized_frame, f"GT (Green): {gt_x:+.2f} | AI (Red): {pred_x:+.2f}", (12, 55), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
        
        status_color = (0, 255, 0) if err_x < 0.10 else (0, 0, 255)
        cv2.putText(resized_frame, f"Steering Error |dX|: {err_x:.4f} | ROI Crop: {crop_ratio:.2f}", (12, 90), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, status_color, 2)

        try:
            cv2.imshow(window_name, resized_frame)
            key = cv2.waitKey(0) & 0xFF

            if key in [ord('q'), 27]: # Q hoặc ESC
                break
            elif key in [ord(' '), ord('n')]: # Next
                img_idx = (img_idx + 1) % total_imgs
            elif key == ord('p'): # Prev
                img_idx = (img_idx - 1 + total_imgs) % total_imgs
            elif key == ord('m'): # Switch Model
                current_model_idx = (current_model_idx % len(config.MODEL_PRESETS)) + 1
                preset = config.MODEL_PRESETS[current_model_idx]
                print(f"[INFO] 🔄 Đã chuyển sang Mô hình [{current_model_idx}]: {preset['name']}")
                model = load_pytorch_model(preset["pth_path"], backbone=preset["backbone"], device="cpu")
                model.eval()
            elif key == ord('c'): # Switch Crop Ratio
                ratios = [0.38, 0.45, 0.50]
                curr_pos = ratios.index(crop_ratio) if crop_ratio in ratios else 1
                crop_ratio = ratios[(curr_pos + 1) % len(ratios)]
                print(f"[INFO] ✂️ Đã đổi Crop ROI Top Ratio: {crop_ratio}")
        except Exception:
            has_display = False
            cv2.destroyAllWindows()

if __name__ == "__main__":
    run_visualizer()
