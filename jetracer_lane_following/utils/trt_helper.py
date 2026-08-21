# -*- coding: utf-8 -*-
"""
TensorRT Helper hỗ trợ chuyển đổi mô hình PyTorch sang TensorRT (torch2trt)
và load mô hình TensorRT để chạy suy luận (Inference) tốc độ cao trên Jetson.
"""

import os
import sys
import torch
import torchvision

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

def load_pytorch_model(model_path, backbone="resnet18", device="cuda"):
    """
    Khởi tạo và load weights cho mô hình ResNet (Regression 2 output: x, y).
    """
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    
    if backbone == "resnet18":
        model = torchvision.models.resnet18(pretrained=False)
        model.fc = torch.nn.Linear(model.fc.in_features, 2)
    elif backbone == "resnet34":
        model = torchvision.models.resnet34(pretrained=False)
        model.fc = torch.nn.Linear(model.fc.in_features, 2)
    elif backbone == "mobilenetv2":
        model = torchvision.models.mobilenet_v2(pretrained=False)
        model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, 2)
    elif backbone in ["mobilenetv3", "mobilenet_v3"]:
        model = torchvision.models.mobilenet_v3_small(pretrained=False)
        model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, 2)
    elif backbone == "shufflenetv2":
        model = torchvision.models.shufflenet_v2_x1_0(pretrained=False)
        model.fc = torch.nn.Linear(model.fc.in_features, 2)
    elif backbone in ["efficientnet_b0", "efficientnet"]:
        model = torchvision.models.efficientnet_b0(pretrained=False)
        model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, 2)
    elif backbone == "convnext_tiny":
        model = torchvision.models.convnext_tiny(pretrained=False)
        model.classifier[2] = torch.nn.Linear(model.classifier[2].in_features, 2)
    elif backbone == "squeezenet":
        model = torchvision.models.squeezenet1_1(pretrained=False)
        model.classifier[1] = torch.nn.Conv2d(512, 2, kernel_size=(1,1))
        model.num_classes = 2
    else:
        model = torchvision.models.resnet18(pretrained=False)
        model.fc = torch.nn.Linear(model.fc.in_features, 2)

    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"[INFO] Đã nạp thành công PyTorch model từ: {model_path}")
    else:
        print(f"[WARNING] Không tìm thấy file model tại: {model_path}. Khởi tạo mô hình ngẫu nhiên.")

    model = model.to(device).eval()
    return model

def convert_to_tensorrt(model, save_trt_path, input_shape=(1, 3, 224, 224), fp16_mode=True):
    """
    Chuyển đổi PyTorch model sang TensorRT bằng thư viện torch2trt.
    """
    try:
        # pyrefly: ignore [missing-import]
        from torch2trt import torch2trt
        print("[INFO] Bắt đầu chuyển đổi mô hình PyTorch sang TensorRT (FP16)... Quá trình có thể mất 1-2 phút.")
        
        x = torch.ones(input_shape).cuda().float()
        model_trt = torch2trt(model, [x], fp16_mode=fp16_mode)
        
        torch.save(model_trt.state_dict(), save_trt_path)
        print(f"[SUCCESS] Đã lưu mô hình TensorRT tại: {save_trt_path}")
        return model_trt
    except ImportError:
        print("[ERROR] Thư viện 'torch2trt' chưa được cài đặt trên Jetson. Sử dụng mô hình PyTorch chuẩn.")
        return None
    except Exception as e:
        print(f"[ERROR] Lỗi khi chuyển đổi TensorRT: {e}")
        return None

def load_tensorrt_model(trt_path, pth_model_fallback=None):
    """
    Nạp mô hình TensorRT đã được lưu dạng state_dict.
    """
    if not os.path.exists(trt_path):
        print(f"[WARNING] Không tìm thấy mô hình TensorRT tại: {trt_path}")
        if pth_model_fallback is not None:
            print("[INFO] Tiến hành tối ưu TensorRT ngay bây giờ...")
            return convert_to_tensorrt(pth_model_fallback, trt_path)
        return None

    try:
        # pyrefly: ignore [missing-import]
        from torch2trt import TRTModule
        model_trt = TRTModule()
        model_trt.load_state_dict(torch.load(trt_path))
        print(f"[INFO] Đã nạp thành công mô hình TensorRT từ: {trt_path}")
        return model_trt
    except Exception as e:
        print(f"[WARNING] Không nạp được mô hình TensorRT ({e}). Sử dụng PyTorch fallback.")
        return None
