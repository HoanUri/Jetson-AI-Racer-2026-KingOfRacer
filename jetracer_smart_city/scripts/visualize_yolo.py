import os
import sys
import glob
import cv2
from ultralytics import YOLO

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(base_dir, "models")
    dataset_val_dir = os.path.join(base_dir, "dataset", "smart_city", "images", "val")
    
    # Quét model
    model_files = sorted(glob.glob(os.path.join(models_dir, "*.pt")) + glob.glob(os.path.join(models_dir, "*.engine")))
    if not model_files:
        print(f"[LỖI] Không tìm thấy file model nào trong: {models_dir}")
        return
        
    # Quét ảnh
    image_paths = sorted(glob.glob(os.path.join(dataset_val_dir, "*.jpg")) + glob.glob(os.path.join(dataset_val_dir, "*.png")))
    if not image_paths:
        print(f"[LỖI] Không tìm thấy ảnh nào trong: {dataset_val_dir}")
        return

    print("\n" + "="*70)
    print(" 👁️ CÔNG CỤ XEM TRỰC QUAN YOLOv8 (TƯƠNG TÁC BÀN PHÍM)")
    print("="*70)
    print(f"📁 Đã tìm thấy {len(image_paths)} ảnh để test.")
    print("----------------------------------------------------------------------")
    print("🎮 ĐIỀU KHIỂN CỬA SỔ:")
    print("   • [Space] / [N] : Xem ảnh tiếp theo")
    print("   • [P]           : Xem ảnh trước đó")
    print("   • [M]           : Đổi Model liên tục (để so sánh độ khôn)")
    print("   • [Q] / [ESC]   : Thoát")
    print("----------------------------------------------------------------------\n")
    
    current_model_idx = 0
    img_idx = 0
    
    print(f"[INFO] 🤖 Đang nạp mô hình ban đầu: {os.path.basename(model_files[current_model_idx])}...")
    model = YOLO(model_files[current_model_idx])
    
    window_name = "YOLOv8 Visualizer (Space: Next | M: Switch Model | Q: Quit)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 800, 600)
    
    while True:
        img_path = image_paths[img_idx]
        
        # YOLO dự đoán ngầm, không tự mở ảnh hay lưu ra file
        results = model.predict(source=img_path, conf=0.25, verbose=False)
        
        # Lấy mảng ma trận ảnh đã được YOLO vẽ sẵn khung (Bounding box)
        annotated_frame = results[0].plot().copy()
        
        # Vẽ thêm Overlay đen mờ ở góc để hiển thị tên model cho dễ nhìn
        cv2.rectangle(annotated_frame, (0, 0), (600, 50), (0, 0, 0), -1)
        
        model_name = os.path.basename(model_files[current_model_idx])
        cv2.putText(annotated_frame, f"Model: {model_name} | Anh: {img_idx+1}/{len(image_paths)}", 
                    (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    
        # Hiển thị bằng OpenCV
        cv2.imshow(window_name, annotated_frame)
        
        # Chờ người dùng bấm phím
        key = cv2.waitKey(0) & 0xFF
        if key in [ord('q'), 27]: # Q or ESC
            break
        elif key in [ord(' '), ord('n')]: # Space or N (Next)
            img_idx = (img_idx + 1) % len(image_paths)
        elif key == ord('p'): # P (Previous)
            img_idx = (img_idx - 1 + len(image_paths)) % len(image_paths)
        elif key == ord('m'): # M (Switch Model)
            current_model_idx = (current_model_idx + 1) % len(model_files)
            print(f"\n[INFO] 🔄 Đã chuyển sang mô hình: {os.path.basename(model_files[current_model_idx])}")
            model = YOLO(model_files[current_model_idx])
            
    cv2.destroyAllWindows()
    print("\n[INFO] Đã đóng công cụ Visualizer.")

if __name__ == "__main__":
    main()
