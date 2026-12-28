# src/ensemble.py

import sys
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, classification_report

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

from src.config import BASE_DIR, DEVICE, CLASSES, BATCH_SIZE
from src.dataset import XRayDataset
from src.augmentations import get_transforms
from src.evaluate import load_trained_model, plot_confusion_matrix, CLASS_NAMES_TR

class EnsembleModel:
    """
    DenseNet-121, ResNet-50 ve EfficientNet-B3 modellerinin
    tahmin olasılıklarını ağırlıklı olarak birleştiren Topluluk Modeli.
    """
    def __init__(self, models_dict, weights=None):
        self.models = models_dict
        # Varsayılan model ağırlıkları (DenseNet medikalde daha güçlü olduğu için hafif yüksek)
        # Örnek: DenseNet: 0.40, ResNet: 0.30, EfficientNet: 0.30
        self.weights = weights or {"densenet121": 0.40, "resnet50": 0.30, "efficientnet_b3": 0.30}

    def predict_probs(self, images):
        ensemble_probs = torch.zeros((images.size(0), len(CLASSES)), device=DEVICE)
        with torch.no_grad():
            for name, model in self.models.items():
                outputs = model(images)
                probs = torch.softmax(outputs, dim=1)
                w = self.weights.get(name, 1.0 / len(self.models))
                ensemble_probs += probs * w
        return ensemble_probs

def main():
    print("=" * 70)
    print("🗳️ PNEUMOAI - ENSEMBLE (TOPLULUK) MODELİ TESTİ")
    print("=" * 70)

    models_dir = BASE_DIR / "models"
    reports_dir = BASE_DIR / "reports" / "week4_evaluation"
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Eğitilmiş modelleri yükle
    active_models = {}
    for name in ["densenet121", "resnet50", "efficientnet_b3"]:
        pth = models_dir / f"best_{name}.pth"
        if pth.exists():
            active_models[name] = load_trained_model(name, pth)
            print(f"✅ {name.upper()} modele yüklendi.")

    if not active_models:
        print("❌ Hiçbir eğitilmiş model bulunamadı!")
        return

    ensemble = EnsembleModel(active_models)

    # Test verisi
    test_transform = get_transforms(split="val")
    test_dataset = XRayDataset(split="test", transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    all_preds = []
    all_labels = []

    print("\n🔄 Ensemble tahminleri yürütülüyor...")
    for images, labels in test_loader:
        images = images.to(DEVICE)
        probs = ensemble.predict_probs(images)
        preds = torch.argmax(probs, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)

    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")

    print(f"\n🌟 ENSEMBLE TEST SONUÇLARI:")
    print(f"   Accuracy : %{acc * 100:.2f}")
    print(f"   Macro F1 : %{macro_f1 * 100:.2f}")

    # Confusion Matrix
    cm_path = reports_dir / "ensemble_confusion_matrix.png"
    plot_confusion_matrix(all_labels, all_preds, "ensemble", cm_path)
    print(f"   Confusion matrix kaydedildi: {cm_path.name}")

    print("\n📋 Detaylı Sınıflandırma Raporu:")
    print(classification_report(all_labels, all_preds, target_names=CLASS_NAMES_TR))

if __name__ == "__main__":
    main()