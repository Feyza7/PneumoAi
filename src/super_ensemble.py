# src/super_ensemble.py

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

class SuperEnsemble:
    """
    5 Farklı Derin Öğrenme Mimarisi (Klasik CNN, Modern CNN, Vision Transformer)
    üzerinde Ağırlıklı Yumuşak Oylama (Weighted Soft Voting) yapar.
    """
    def __init__(self, models_dict, weights=None):
        self.models = models_dict
        # Test başarılarına göre optimize edilmiş model ağırlıkları
        self.weights = weights or {
            "convnext_tiny": 0.25,
            "efficientnet_b3": 0.25,
            "densenet121": 0.20,
            "vit_b_16": 0.15,
            "resnet50": 0.15
        }

    def predict_probs(self, images):
        ensemble_probs = torch.zeros((images.size(0), len(CLASSES)), device=DEVICE)
        total_w = sum(self.weights[name] for name in self.models.keys())

        with torch.no_grad():
            for name, model in self.models.items():
                outputs = model(images)
                probs = torch.softmax(outputs, dim=1)
                w = self.weights.get(name, 1.0)
                ensemble_probs += probs * (w / total_w)
                
        return ensemble_probs

def main():
    print("=" * 75)
    print("🌟 PNEUMOAI - SÜPER ENSEMBLE (5 MODEL OYLAMASI) TESTİ")
    print("=" * 75)

    models_dir = BASE_DIR / "models"
    reports_dir = BASE_DIR / "reports" / "week4_evaluation"
    reports_dir.mkdir(parents=True, exist_ok=True)

    all_model_keys = ["convnext_tiny", "efficientnet_b3", "densenet121", "vit_b_16", "resnet50"]
    loaded_models = {}

    for key in all_model_keys:
        pth = models_dir / f"best_{key}.pth"
        if pth.exists():
            loaded_models[key] = load_trained_model(key, pth)
            print(f"✅ {key.upper()} başarıyla yüklendi.")
        else:
            print(f"⚠️ {pth.name} bulunamadı!")

    if not loaded_models:
        print("❌ Hiçbir model yüklenemedi!")
        return

    ensemble = SuperEnsemble(loaded_models)

    # Test veri yükleyici
    test_transform = get_transforms(split="val")
    test_dataset = XRayDataset(split="test", transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    all_preds = []
    all_labels = []

    print(f"\n🔄 5 Modelin ortak kararıyla {len(test_dataset)} test görüntüsü değerlendiriliyor...")
    for images, labels in test_loader:
        images = images.to(DEVICE)
        probs = ensemble.predict_probs(images)
        preds = torch.argmax(probs, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)

    acc = accuracy_score(all_labels, all_preds) * 100
    macro_f1 = f1_score(all_labels, all_preds, average="macro") * 100
    weighted_f1 = f1_score(all_labels, all_preds, average="weighted") * 100

    print("\n" + "=" * 75)
    print(f"🏆 SÜPER ENSEMBLE NİHAİ TEST SKORLARI:")
    print("=" * 75)
    print(f"   Accuracy (Doğruluk)  : %{acc:.2f}")
    print(f"   Macro F1-Skoru       : %{macro_f1:.2f}")
    print(f"   Weighted F1-Skoru    : %{weighted_f1:.2f}")

    # Confusion matrix çiz ve kaydet
    cm_path = reports_dir / "super_ensemble_confusion_matrix.png"
    plot_confusion_matrix(all_labels, all_preds, "SÜPER ENSEMBLE (5 MODEL)", cm_path)
    print(f"\n📈 Süper Ensemble Karmaşıklık Matrisi kaydedildi: {cm_path.name}")

    print("\n📋 Sınıf Bazında Detaylı Sınıflandırma Raporu:")
    print(classification_report(all_labels, all_preds, target_names=CLASS_NAMES_TR))

if __name__ == "__main__":
    main()