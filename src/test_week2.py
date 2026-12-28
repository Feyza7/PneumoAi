import sys
from pathlib import Path

# Windows terminal UTF-8 encoding desteği
if sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import cv2
import numpy as np
import matplotlib.pyplot as plt
import albumentations as A
import torch
from torch.utils.data import DataLoader

# Proje kök dizinini Python yoluna ekle
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

from src.config import DATA_DIR, OUTPUT_DIR, CLASSES, BATCH_SIZE
from src.dataset import XRayDataset
from src.augmentations import get_transforms
from src.sampler import calculate_class_weights, get_weighted_sampler

def visualize_augmentations():
    """
    Her sınıftan örnek bir görüntü alarak:
    1. Orijinal
    2. Sadece CLAHE (Tıbbi Kontrast İyileştirme)
    3. CLAHE + Veri Artırma (Shift/Scale/Rotate/Brightness)
    hallerini yan yana görselleştirir ve kaydeder.
    """
    print("🎨 Augmentation ve CLAHE görselleştirmesi hazırlanıyor...")
    
    # Görselleştirme için normalize edilmemiş dönüşümler
    clahe_transform = A.Compose([
        A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=1.0)
    ])
    
    train_aug_transform = A.Compose([
        A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=1.0),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.08, rotate_limit=10, border_mode=cv2.BORDER_CONSTANT, value=0, p=1.0),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=1.0),
        A.HorizontalFlip(p=0.5)
    ])
    
    fig, axes = plt.subplots(len(CLASSES), 3, figsize=(12, 3.2 * len(CLASSES)))
    plt.subplots_adjust(hspace=0.3, wspace=0.1)
    
    for row_idx, cls_name in enumerate(CLASSES):
        cls_dir = DATA_DIR / "train" / cls_name
        images = list(cls_dir.glob("*.jpg"))
        if not images:
            continue
            
        sample_path = str(images[0])
        orig = cv2.imread(sample_path, cv2.IMREAD_GRAYSCALE)
        orig_rgb = cv2.cvtColor(orig, cv2.COLOR_GRAY2RGB)
        
        # Dönüşümleri uygula
        clahe_img = clahe_transform(image=orig_rgb)["image"]
        aug_img = train_aug_transform(image=orig_rgb)["image"]
        
        # 1. Orijinal
        axes[row_idx, 0].imshow(orig_rgb)
        axes[row_idx, 0].set_title(f"{cls_name}\n(Orijinal)", fontsize=11, fontweight="bold")
        axes[row_idx, 0].axis("off")
        
        # 2. CLAHE
        axes[row_idx, 1].imshow(clahe_img)
        axes[row_idx, 1].set_title("CLAHE Kontrast", fontsize=11)
        axes[row_idx, 1].axis("off")
        
        # 3. Augmentation
        axes[row_idx, 2].imshow(aug_img)
        axes[row_idx, 2].set_title("CLAHE + Augmentation", fontsize=11)
        axes[row_idx, 2].axis("off")
        
    save_path = OUTPUT_DIR / "augmentation_comparison.png"
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"✅ Görselleştirme kaydedildi: {save_path}")

def test_data_pipeline():
    """
    DataLoader, Dataset ve Sampler'ın hatasız çalıştığını test eder.
    """
    print("\n🔍 PyTorch Dataset ve DataLoader test ediliyor...")
    
    # 1. Datasetleri oluştur
    train_transform = get_transforms(split="train")
    val_transform = get_transforms(split="val")
    
    train_dataset = XRayDataset(split="train", transform=train_transform)
    val_dataset = XRayDataset(split="val", transform=val_transform)
    
    print(f"   Train örnek sayısı : {len(train_dataset)}")
    print(f"   Val örnek sayısı   : {len(val_dataset)}")
    
    # 2. Sınıf Ağırlıkları (Class Weights) Testi
    class_weights = calculate_class_weights(train_dataset)
    print("\n⚖️ Kayıp Fonksiyonu (Loss) için Hesaplanan Sınıf Ağırlıkları:")
    for cls_name, w in zip(CLASSES, class_weights):
        print(f"   {cls_name:<25} → Ağırlık: {w.item():.4f}")
        
    # 3. WeightedRandomSampler Testi
    sampler = get_weighted_sampler(train_dataset)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=0  # Windows test uyumluluğu için
    )
    
    # 4. İlk batch'i çek ve boyutları doğrula
    images, labels = next(iter(train_loader))
    print(f"\n📦 İlk Batch Başarıyla Çekildi:")
    print(f"   Batch Görüntü Boyutu : {images.shape} (Batch, Kanal, Yükseklik, Genişlik)")
    print(f"   Batch Etiket Boyutu  : {labels.shape}")
    print(f"   Batch Etiket Dağılımı: {torch.bincount(labels, minlength=len(CLASSES)).tolist()}")
    print("\n🎉 Tebrikler! 2. Hafta ön işleme ve veri pipeline'ı tamamen hazır ve çalışıyor!")

if __name__ == "__main__":
    visualize_augmentations()
    test_data_pipeline()
