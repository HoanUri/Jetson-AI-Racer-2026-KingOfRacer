import time
import sys
import numpy as np
from pathlib import Path

# Thêm thư mục gốc vào đường dẫn để import
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from perception.trt_yolo import TRTYolov8

def compare_models():
    model_dir = Path("models")
    # Quét tất cả file .pt trong thư mục models
    models = list(model_dir.glob("*.pt"))
    
    if not models:
        print("[LỖI] Không có file .pt nào trong thư mục models/")
        return
        
    print(f"\n🚀 BẮT ĐẦU SO SÁNH {len(models)} MÔ HÌNH...")
    print("Hệ thống sẽ chạy thử 50 khung hình cho mỗi mô hình để đo đạc tốc độ FPS và Độ trễ (Latency)...\n")
    
    results = []
    # Tạo một ảnh giả lập 640x480 để test tốc độ (đỡ phải mở camera)
    dummy_image = np.full((480, 640, 3), (80, 80, 80), dtype=np.uint8)
    
    for m in models:
        print(f"Đang kiểm tra: {m.name} ...")
        try:
            # Khởi tạo mô hình
            perception = TRTYolov8(engine_path=str(m), force_mock=False)
            
            # Khởi động (Warm-up) để máy load vào RAM
            for _ in range(5):
                perception.infer(dummy_image)
                
            # Bắt đầu đo tốc độ thực sự
            latencies = []
            t_start_total = time.perf_counter()
            
            for _ in range(50):
                t0 = time.perf_counter()
                perception.infer(dummy_image)
                t1 = time.perf_counter()
                latencies.append((t1 - t0) * 1000.0)
                
            total_time = time.perf_counter() - t_start_total
            avg_fps = 50 / total_time
            avg_latency = np.mean(latencies)
            
            results.append({
                "name": m.name,
                "size": f"{m.stat().st_size / (1024*1024):.1f} MB",
                "fps": avg_fps,
                "latency": avg_latency
            })
            print(f" -> Xong! FPS: {avg_fps:.1f}\n")
            
        except Exception as e:
            print(f" -> [LỖI] Không thể chạy mô hình này: {e}\n")
            
    # IN BẢNG SO SÁNH
    print("=" * 85)
    print("🏆 BẢNG XẾP HẠNG TỐC ĐỘ CÁC MÔ HÌNH AI (ĐO TRÊN MÁY TÍNH HIỆN TẠI)")
    print("=" * 85)
    print(f"{'Tên Mô Hình':<35} | {'Dung Lượng':<12} | {'Tốc độ (FPS)':<15} | {'Độ trễ (Latency)':<15}")
    print("-" * 85)
    
    # Sắp xếp theo FPS giảm dần (Nhanh nhất lên đầu)
    results.sort(key=lambda x: x["fps"], reverse=True)
    
    for r in results:
        print(f"{r['name']:<35} | {r['size']:<12} | {r['fps']:<15.1f} | {r['latency']:<15.1f} ms")
        
    print("=" * 85)
    print("* LƯU Ý QUAN TRỌNG:")
    print("  - Đây là tốc độ đo trên CPU của Laptop, chưa phải tốc độ thật.")
    print("  - Khi bạn nạp vào xe JetRacer và chạy lệnh ép xung (TensorRT), tốc độ (FPS)")
    print("    sẽ còn BÙNG NỔ tăng gấp 5-10 lần nữa!\n")

if __name__ == "__main__":
    compare_models()
