# src/evaluate.py

import sys
from pathlib import Path

# Windows konsol UTF-8 desteği
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

from src.config import BASE_DIR, DEVICE, CLASSES, BATCH_SIZE
from src.dataset import XRayDataset
from src.augmentations import get_transforms
from src.models import build_model

CLASS_NAMES_TR = [
    "Normal",
    "Bakteriyel",
    "Viral",
    "COVID-19",
    "Tüberküloz"
]

def load_trained_model(model_name: str, model_path: Path):
    model = build_model(model_name=model_name, num_classes=len(CLASSES), pretrained=False)
    if not model_path.exists():
        raise FileNotFoundError(f"Model dosyası bulunamadı: {model_path}")
    state_dict = torch.load(model_path, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model

def evaluate_model(model, test_loader):
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(probs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    return np.array(all_labels), np.array(all_preds), np.array(all_probs)

def plot_confusion_matrix(labels, preds, model_name: str, save_path: Path):
    cm = confusion_matrix(labels, preds)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm_norm, annot=True, fmt=".2%", cmap="Blues",
        xticklabels=CLASS_NAMES_TR, yticklabels=CLASS_NAMES_TR, ax=ax
    )
    ax.set_title(f"Karmaşıklık Matrisi (Confusion Matrix) - {model_name.upper()}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Tahmin Edilen Sınıf", fontsize=11)
    ax.set_ylabel("Gerçek Sınıf", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

def main():
    print("=" * 70)
    print("📊 PNEUMOAI - MODELLERİN TEST SETİ DEĞERLENDİRMESİ")
    print("=" * 70)

    reports_dir = BASE_DIR / "reports" / "week4_evaluation"
    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir = BASE_DIR / "models"

    # Test veri yükleyici
    test_transform = get_transforms(split="val")
    test_dataset = XRayDataset(split="test", transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    print(f"📁 Test setindeki toplam görüntü sayısı: {len(test_dataset)}\n")

    model_names = ["densenet121", "resnet50", "efficientnet_b3"]
    comparison_results = []

    for name in model_names:
        weight_file = models_dir / f"best_{name}.pth"
        if not weight_file.exists():
            print(f"⚠️ {weight_file.name} bulunamadı, bu model atlanıyor.")
            continue

        print(f"🔍 {name.upper()} Modeli Değerlendiriliyor...")
        model = load_trained_model(name, weight_file)
        labels, preds, probs = evaluate_model(model, test_loader)

        acc = accuracy_score(labels, preds)
        macro_f1 = f1_score(labels, preds, average="macro")
        weighted_f1 = f1_score(labels, preds, average="weighted")

        print(f"   Accuracy    : %{acc * 100:.2f}")
        print(f"   Macro F1    : %{macro_f1 * 100:.2f}")
        print(f"   Weighted F1 : %{weighted_f1 * 100:.2f}")

        # Confusion matrix çiz
        cm_path = reports_dir / f"{name}_confusion_matrix.png"
        plot_confusion_matrix(labels, preds, name, cm_path)
        print(f"   Matris kaydedildi: {cm_path.name}")

        # Sınıf bazında detaylı rapor
        report = classification_report(labels, preds, target_names=CLASS_NAMES_TR, output_dict=True)
        comparison_results.append({
            "Model": name.upper(),
            "Accuracy": round(acc * 100, 2),
            "Macro F1": round(macro_f1 * 100, 2),
            "Weighted F1": round(weighted_f1 * 100, 2),
            "Normal Recall": round(report["Normal"]["recall"] * 100, 2),
            "Bakteriyel Recall": round(report["Bakteriyel"]["recall"] * 100, 2),
            "Viral Recall": round(report["Viral"]["recall"] * 100, 2),
            "COVID Recall": round(report["COVID-19"]["recall"] * 100, 2),
            "TB Recall": round(report["Tüberküloz"]["recall"] * 100, 2),
        })
        print("-" * 70)

    # Karşılaştırma tablosunu kaydet
    if comparison_results:
        df_comp = pd.DataFrame(comparison_results)
        csv_path = reports_dir / "model_comparison_table.csv"
        df_comp.to_csv(csv_path, index=False)
        print("\n🏆 KARŞILAŞTIRMA ÖZET TABLOSU:")
        print(df_comp.to_string(index=False))
        print(f"\n💾 Tablo kaydedildi: {csv_path}")

if __name__ == "__main__":
    main()