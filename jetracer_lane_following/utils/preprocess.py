# -*- coding: utf-8 -*-
"""
Tiền xử lý hình ảnh (Image Preprocessing) trước khi đưa vào mô hình AI.
Tối ưu hóa GPU PyTorch Tensor transform để đạt FPS cao nhất trên Jetson.
"""

import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image

class ImagePreprocessor:
    """
    Class xử lý ảnh từ OpenCV BGR sang PyTorch Tensor chuẩn hóa ImageNet.
    """
    def __init__(self, crop_top_ratio=0.35, input_size=(224, 224), mean=None, std=None, device='cuda'):
        self.crop_top_ratio = crop_top_ratio
        self.input_size = input_size
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        if mean is None:
            mean = [0.485, 0.456, 0.406]
        if std is None:
            std = [0.229, 0.224, 0.225]

        # Pipeline biến đổi ảnh chuẩn hóa
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])

    def preprocess(self, image_bgr):
        """
        Thực hiện crop ROI, resize và chuẩn hóa ảnh BGR thành PyTorch Tensor (1, 3, H, W).
        
        Args:
            image_bgr (numpy.ndarray): Khung hình BGR từ camera.
            
        Returns:
            torch.Tensor: Tensor ảnh đã chuẩn hóa trên GPU (1, 3, 224, 224).
        """
        if image_bgr is None:
            return None

        h, w, _ = image_bgr.shape

        # 1. Crop phần trên của ảnh (chỉ giữ lại mặt đường phía trước xe)
        start_y = int(h * self.crop_top_ratio)
        roi_img = image_bgr[start_y:h, 0:w]

        # 2. Resize về kích thước đầu vào của mô hình AI (224, 224)
        resized_img = cv2.resize(roi_img, self.input_size, interpolation=cv2.INTER_LINEAR)

        # 3. Chuyển BGR sang RGB
        rgb_img = cv2.cvtColor(resized_img, cv2.COLOR_BGR2RGB)

        # 4. Chuyển sang PIL Image & Áp dụng Transform Tensor
        pil_img = Image.fromarray(rgb_img)
        tensor_img = self.transform(pil_img).unsqueeze(0) # Thêm batch dimension (1, C, H, W)

        return tensor_img.to(self.device)
