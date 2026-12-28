# src/train.py

import sys
import argparse
from pathlib import Path

# Windows console UTF-8 desteği
if sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

from src.config import BASE_DIR, BATCH_SIZE, DEVICE, CLASSES
from src.dataset import XRayDataset
from src.augmentations import get_transforms
from src.sampler import calculate_class_weights, get_weighted_sampler
from src.models import build_model
from src.trainer import Trainer

def parse_args():
    parser = argparse.ArgumentParser(description="PneumoAI Model Eğitimi")
    parser.add_argument("--model", type=str, default="convnext_tiny", 
                        choices=["resnet50", "densenet121", "efficientnet_b3", "convnext_tiny", "vit_b_16"],
                        help="Eğitilecek model mimarisi")
    parser.add_argument("--epochs", type=int, default=10, help="Epoch sayısı")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE, help="Batch boyutu")
    parser.add_argument("--lr", type=float, default=1e-4, help="Öğrenme oranı (Learning rate)")
    return parser.parse_args()

def main():
    args = parse_args()
    
    print("=" * 65)
    print(f"🧠 PNEUMOAI MODEL EĞİTİMİ: {args.model.upper()}")
    print("=" * 65)

    # 1. Dataset ve DataLoader Hazırlığı
    train_transform = get_transforms(split="train")
    val_transform = get_transforms(split="val")

    train_dataset = XRayDataset(split="train", transform=train_transform)
    val_dataset = XRayDataset(split="val", transform=val_transform)

    sampler = get_weighted_sampler(train_dataset)
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        sampler=sampler, 
        num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=0
    )

    # 2. Sınıf Ağırlıklı Kayıp Fonksiyonu (Weighted Cross-Entropy)
    class_weights = calculate_class_weights(train_dataset).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # 3. Modeli Oluştur
    model = build_model(model_name=args.model, num_classes=len(CLASSES), pretrained=True)
    model = model.to(DEVICE)

    # 4. Optimizer ve Scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    # 5. Modellerin ve Raporların Kayıt Yolları
    models_dir = BASE_DIR / "models"
    reports_dir = BASE_DIR / "reports" / "week3_training"
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 6. Eğitimi Başlat
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=DEVICE,
        model_name=args.model,
        save_dir=models_dir
    )

    trainer.train(num_epochs=args.epochs, patience=3)

    # 7. Grafiği Kaydet
    plot_path = reports_dir / f"{args.model}_training_curve.png"
    trainer.plot_history(plot_path)

if __name__ == "__main__":
    main()