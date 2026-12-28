# src/generate_missing_matrices.py

import sys
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

from src.config import BASE_DIR, DEVICE, BATCH_SIZE
from src.dataset import XRayDataset
from src.augmentations import get_transforms
from src.evaluate import load_trained_model, evaluate_model, plot_confusion_matrix, CLASS_NAMES_TR

def main():
    print("=" * 70)
    print("📊 CONVNEXT VE VIT KARMAŞIKLIK MATRİSLERİ ÜRETİLİYOR")
    print("=" * 70)

    reports_dir = BASE_DIR / "reports" / "week4_evaluation"
    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir = BASE_DIR / "models"

    # Test verisini hazırla
    test_transform = get_transforms(split="val")
    test_dataset = XRayDataset(split="test", transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    target_models = [
        ("ConvNeXt-Tiny", "convnext_tiny"),
        ("ViT-B/16", "vit_b_16")
    ]

    for disp_name, key_name in target_models:
        weight_path = models_dir / f"best_{key_name}.pth"
        if not weight_path.exists():
            print(f"⚠️ {weight_path.name} bulunamadı, atlanıyor.")
            continue

        print(f"\n🔍 {disp_name} için matris çiziliyor...")
        model = load_trained_model(key_name, weight_path)
        labels, preds, _ = evaluate_model(model, test_loader)

        # Görseli kaydet
        save_path = reports_dir / f"{key_name}_confusion_matrix.png"
        plot_confusion_matrix(labels, preds, disp_name, save_path)
        print(f"✅ Kaydedildi: {save_path.name}")

        print(f"\n📋 {disp_name} Sınıf Bazında Detaylı Rapor:")
        print(classification_report(labels, preds, target_names=CLASS_NAMES_TR))

    print("\n🎉 Tüm karmaşıklık matrisleri tamamlandı!")

if __name__ == "__main__":
    main()