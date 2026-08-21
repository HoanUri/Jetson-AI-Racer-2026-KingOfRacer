"""
Module Road Follower (Mô hình CNN ResNet18 Bám Làn Huấn Luyện Từ Xe JetRacer).
Tải và chạy mô hình PyTorch / TensorRT bám làn đường đã train (ví dụ: best_steering_model.pth),
dự đoán góc lái (x-coordinate offset) thời gian thực.
"""

import time
import numpy as np
import cv2
from pathlib import Path
from typing import Optional

# Thử import PyTorch / Torchvision
HAS_TORCH = False
try:
    import torch
    import torchvision.transforms as transforms
    import torchvision.models as models
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class RoadFollower:
    """
    Mô hình CNN (ResNet18) bám làn đường tiêu chuẩn của NVIDIA JetRacer.
    Dự đoán độ lệch x trong khoảng [-1.0, 1.0].
    """
    def __init__(self, model_path: str = "models/best_steering_model.pth"):
        self.model_path = model_path
        self.device = torch.device("cuda" if HAS_TORCH and torch.cuda.is_available() else "cpu") if HAS_TORCH else "cpu"
        self.model = None

        # Tiền xử lý chuẩn của JetRacer (Normalize Image)
        if HAS_TORCH:
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])

        self._load_model()

    def _load_model(self):
        if not HAS_TORCH:
            print("[RoadFollower] Không tìm thấy PyTorch. Chế độ bám làn Fallback.")
            return

        if self.model_path is None:
            print("[RoadFollower] Không sử dụng mô hình bám làn AI. Chế độ bám làn OpenCV truyền thống.")
            return

        p = Path(self.model_path)
        if not p.exists():
            print(f"[RoadFollower] Chưa thấy file {self.model_path}. Chế độ bám làn Fallback.")
            return

        try:
            # Khởi tạo mô hình ResNet34 để chạy tương thích với các model bám làn số 4, 5...
            self.model = models.resnet34(pretrained=False)
            self.model.fc = torch.nn.Linear(self.model.fc.in_features, 2)
            self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
            self.model.to(self.device)
            self.model.eval()
            print(f"[RoadFollower] Khởi tạo thành công mô hình bám làn ResNet34 từ: {self.model_path}")
        except Exception as e:
            print(f"[RoadFollower] Không thể load mô hình bám làn ({e}). Sử dụng chế độ bám làn mặc định.")
            self.model = None

    def predict(self, frame: np.ndarray) -> float:
        """
        Dự đoán góc lái bám làn từ ảnh camera.
        Trả về giá trị x trong khoảng [-1.0, 1.0].
        """
        if self.model is None or not HAS_TORCH:
            return 0.0

        try:
            # Preprocess frame
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (224, 224))
            tensor = self.transform(img).unsqueeze(0).to(self.device)

            with torch.no_grad():
                output = self.model(tensor).cpu().numpy()[0]
                # output[0] tương ứng với x (góc lái)
                steering_x = float(output[0])
                steering_x = float(np.clip(steering_x, -1.0, 1.0))
                return steering_x
        except Exception as e:
            return 0.0
