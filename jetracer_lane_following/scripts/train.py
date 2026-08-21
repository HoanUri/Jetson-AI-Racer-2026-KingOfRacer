# -*- coding: utf-8 -*-
"""
Script Huấn luyện Mô hình PyTorch (ResNet18/34) cho bài toán Lane Following.
Đầu vào: Bộ dữ liệu ảnh được gán nhãn vị trí điểm đích (x, y) trên mặt đường.
Đầu ra: File weights best_steering_model.pth lưu tại thư mục /models.
"""

import os
import glob
import sys
import cv2
import torch
import torchvision
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
import argparse
import datetime
import shutil
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import warnings
warnings.filterwarnings("ignore")

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import config

# 1. Dataset Custom đọc nhãn từ tên file + Hỗ trợ Horizontal Flip Augmentation (Tự động nhân đôi dữ liệu & cân bằng góc lái)
class RoadXYDataset(Dataset):
    """
    Dataset đọc ảnh, thực hiện crop ROI theo crop_top_ratio và lấy nhãn (x, y).
    Hỗ trợ Horizontal Flip Augmentation.
    """
    def __init__(self, directory, transform=None, crop_top_ratio=0.50, augment_flip=True):
        self.directory = directory
        self.transform = transform
        self.crop_top_ratio = crop_top_ratio
        self.augment_flip = augment_flip
        self.file_paths = glob.glob(os.path.join(directory, "*.jpg")) + glob.glob(os.path.join(directory, "*.png"))

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        path = self.file_paths[idx]
        image = Image.open(path).convert("RGB")

        w, h = image.size
        top_cut = int(h * self.crop_top_ratio)
        image = image.crop((0, top_cut, w, h))

        filename = os.path.basename(path)
        parts = filename.split("_")
        
        try:
            x = float(parts[1])
            y = float(parts[2])
            
            if x > 1.0 or x < -1.0:
                x = (x - 112.0) / 112.0
            if y > 1.0 or y < -1.0:
                y = (y - 112.0) / 112.0
        except Exception:
            x, y = 0.0, 0.0

        if self.augment_flip and torch.rand(1).item() > 0.5:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            x = -x

        label = torch.tensor([x, y], dtype=torch.float32)

        if self.transform:
            image = self.transform(image)

        return image, label

def train_model(dataset_dir, output_model_path, epochs=25, batch_size=16, lr=1e-3, backbone="resnet18", crop_ratio=0.45, mode="combo", hard_corner_weight=1.0, use_cutout=False, scheduler_type="plateau"):
    """
    Huấn luyện mô hình PyTorch với chế độ combo (4 ý tưởng) hoặc basic (chỉ crop),
    hỗ trợ Hard Corner Mining, Random Cutout, và Cosine LR Scheduler.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[INFO] Bắt đầu huấn luyện mô hình trên thiết bị: {device}")

    transform_list = []
    if mode == "basic":
        print(f"[MODE 🔵] BẢN CƠ BẢN: Crop Ratio {crop_ratio:.2f} | Không Augmentation | Loss: MSELoss")
        transform_list = [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ]
        augment_flip = False
        criterion = nn.MSELoss(reduction='none')
    else:
        print(f"[MODE 🚀] BẢN SIÊU COMBO: Crop Ratio {crop_ratio:.2f} | Flip + ColorJitter/Blur | Loss: SmoothL1Loss")
        transform_list = [
            transforms.ColorJitter(brightness=0.30, contrast=0.30, saturation=0.30),
            transforms.GaussianBlur(kernel_size=(3, 3), sigma=(0.1, 1.5)),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ]
        augment_flip = True
        criterion = nn.SmoothL1Loss(reduction='none')

    if use_cutout:
        print("[TRICK 🛡️] Áp dụng Random Cutout/Erasing Augmentation (Chống nhiễu bóng râm / vết bẩn sa bàn)")
        transform_list.append(transforms.RandomErasing(p=0.5, scale=(0.02, 0.2), ratio=(0.5, 2.0)))

    train_transform = transforms.Compose(transform_list)

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    if not os.path.exists(dataset_dir) or len(glob.glob(os.path.join(dataset_dir, "*"))) == 0:
        print(f"[ERROR] Không tìm thấy dữ liệu ảnh trong thư mục: {dataset_dir}")
        return

    full_dataset = RoadXYDataset(dataset_dir, transform=train_transform, crop_top_ratio=crop_ratio, augment_flip=augment_flip)
    val_size = int(len(full_dataset) * 0.2)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    num_workers = 0 if os.name == 'nt' else 2
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    if backbone == "resnet34":
        model = torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, 2)
    elif backbone == "mobilenetv2":
        model = torchvision.models.mobilenet_v2(weights=torchvision.models.MobileNet_V2_Weights.DEFAULT)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    elif backbone in ["mobilenetv3", "mobilenetv3_small"]:
        model = torchvision.models.mobilenet_v3_small(weights=torchvision.models.MobileNet_V3_Small_Weights.DEFAULT)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, 2)
    elif backbone == "shufflenetv2":
        model = torchvision.models.shufflenet_v2_x1_0(weights=torchvision.models.ShuffleNet_V2_X1_0_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, 2)
    elif backbone in ["efficientnet_b0", "efficientnet"]:
        model = torchvision.models.efficientnet_b0(weights=torchvision.models.EfficientNet_B0_Weights.DEFAULT)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    elif backbone == "convnext_tiny":
        model = torchvision.models.convnext_tiny(weights=torchvision.models.ConvNeXt_Tiny_Weights.DEFAULT)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, 2)
    elif backbone == "squeezenet":
        model = torchvision.models.squeezenet1_1(weights=torchvision.models.SqueezeNet1_1_Weights.DEFAULT)
        model.classifier[1] = nn.Conv2d(512, 2, kernel_size=(1,1))
        model.num_classes = 2
    else:
        model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, 2)
    model = model.to(device)

    if hard_corner_weight > 1.0:
        print(f"[TRICK 🎯] Áp dụng Hard Corner Mining (Trọng số cua gấp |x| > 0.35: {hard_corner_weight:.1f}x)")

    optimizer = optim.Adam(model.parameters(), lr=lr)

    if scheduler_type == "cosine":
        print("[SCHEDULER 🔄] Sử dụng Cosine Annealing Warm Restarts LR Scheduler")
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
    else:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)

    best_loss = float('inf')
    total_batches = len(train_loader)

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for step, (images, labels) in enumerate(train_loader, 1):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            raw_loss = criterion(outputs, labels)
            
            if hard_corner_weight > 1.0:
                weights = torch.ones_like(labels[:, 0])
                weights[torch.abs(labels[:, 0]) > 0.35] = hard_corner_weight
                loss = (raw_loss * weights.unsqueeze(1)).mean()
            else:
                loss = raw_loss.mean()

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)

            if step % 50 == 0 or step == total_batches:
                print(f"  [Epoch {epoch+1}/{epochs}] Batch [{step}/{total_batches}] - Current Loss: {loss.item():.5f}", flush=True)

        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                raw_loss = criterion(outputs, labels)
                val_loss += raw_loss.mean().item() * images.size(0)

        val_loss /= len(val_loader.dataset)
        
        if scheduler_type == "cosine":
            scheduler.step()
        else:
            scheduler.step(val_loss)

        print(f"==> Epoch [{epoch+1}/{epochs}] - Train Loss: {train_loss:.5f} | Val Loss: {val_loss:.5f}", flush=True)

        if val_loss < best_loss:
            best_loss = val_loss
            os.makedirs(os.path.dirname(output_model_path), exist_ok=True)
            torch.save(model.state_dict(), output_model_path)
            print(f"--> [SAVED] Đã lưu mô hình tốt nhất với Val Loss: {best_loss:.5f}", flush=True)

    print(f"[SUCCESS] Huấn luyện hoàn tất! Model lưu tại: {output_model_path}\n", flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Huan luyen mo hinh PyTorch cho xe JetRacer Lane Following")
    parser.add_argument("--dataset", type=str, default=None, help="Thu muc chua du lieu anh train")
    parser.add_argument("--name", type=str, default="best_steering_model.pth", help="Ten file model xuat ra (vi du: model_basic.pth)")
    parser.add_argument("--epochs", type=int, default=25, help="So luot huan luyen (epochs)")
    parser.add_argument("--batch-size", type=int, default=16, help="Kich thuoc batch")
    parser.add_argument("--lr", type=float, default=1e-3, help="Toc do hoc (learning rate)")
    parser.add_argument("--backbone", type=str, default="resnet18", choices=["resnet18", "resnet34", "mobilenetv2", "mobilenetv3", "shufflenetv2", "efficientnet_b0", "convnext_tiny", "squeezenet"], help="Kien truc mang backbone")
    parser.add_argument("--crop-ratio", type=float, default=0.45, help="Ty le crop ROI top (0.50 hoac 0.45)")
    parser.add_argument("--mode", type=str, default="combo", choices=["combo", "basic"], help="Che do train: basic (chi crop) hoac combo (4 y tuong)")
    parser.add_argument("--hard-corner-weight", type=float, default=1.0, help="Trong so Loss cho cua gap (|x| > 0.35)")
    parser.add_argument("--use-cutout", action="store_true", help="Ap dung Random Cutout / Erasing Augmentation")
    parser.add_argument("--scheduler", type=str, default="plateau", choices=["plateau", "cosine"], help="Bo dieu chinh Toc do hoc (LR Scheduler)")
    parser.add_argument("--no-backup", action="store_true", help="Khong tu dong sao luu model cu")
    
    args = parser.parse_args()

    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATASET_DIR = args.dataset if args.dataset else os.path.join(BASE_DIR, "dataset")
    
    model_name = args.name if args.name.endswith(".pth") else f"{args.name}.pth"
    MODEL_OUTPUT = os.path.join(BASE_DIR, "models", model_name)
    
    if os.path.exists(MODEL_OUTPUT) and not args.no_backup:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_filename = f"{os.path.splitext(model_name)[0]}_backup_{timestamp}.pth"
        backup_path = os.path.join(BASE_DIR, "models", backup_filename)
        shutil.copy2(MODEL_OUTPUT, backup_path)
        print(f"[BACKUP] 🛡️ Đã sao lưu model hiện tại thành: {backup_filename}")

    train_model(
        dataset_dir=DATASET_DIR,
        output_model_path=MODEL_OUTPUT,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        backbone=args.backbone,
        crop_ratio=args.crop_ratio,
        mode=args.mode,
        hard_corner_weight=args.hard_corner_weight,
        use_cutout=args.use_cutout,
        scheduler_type=args.scheduler
    )
