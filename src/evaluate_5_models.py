# src/evaluate_5_models.py

import sys
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import torch
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

from src.config import BASE_DIR, DEVICE, BATCH_SIZE
from src.dataset import XRayDataset
from src.augmentations import get_transforms
from src.evaluate import load_trained_model, evaluate_model, CLASS_NAMES_TR

def main():
    print("=" * 75)
    print("🏆 PNEUMOAI - 5 FARKLI DERİN ÖĞRENME MİMARİSİ BÜYÜK KARŞILAŞTIRMASI")
    print("   (Klasik CNN vs Modern CNN vs Vision Transformer)")
    print("=" * 75)

    reports_dir = BASE_DIR / "reports" / "week4_evaluation"
    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir = BASE_DIR / "models"

    test_transform = get_transforms(split="val")
    test_dataset = XRayDataset(split="test", transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model_list = [
        ("ResNet-50", "resnet50", "Klasik CNN"),
        ("DenseNet-121", "densenet121", "Klasik CNN (Medikal)"),
        ("EfficientNet-B3", "efficientnet_b3", "Ölçekli CNN"),
        ("ConvNeXt-Tiny", "convnext_tiny", "Modern CNN (2022)"),
        ("ViT-B/16", "vit_b_16", "Vision Transformer")
    ]

    results = []

    for disp_name, key_name, category in model_list:
        weight_path = models_dir / f"best_{key_name}.pth"
        if not weight_path.exists():
            print(f"⚠️ {weight_path.name} bulunamadı, atlanıyor.")
            continue

        print(f"🔍 {disp_name} ({category}) test ediliyor...")
        model = load_trained_model(key_name, weight_path)
        labels, preds, _ = evaluate_model(model, test_loader)

        acc = accuracy_score(labels, preds) * 100
        macro_f1 = f1_score(labels, preds, average="macro") * 100
        weighted_f1 = f1_score(labels, preds, average="weighted") * 100

        results.append({
            "Model": disp_name,
            "Mimari Türü": category,
            "Accuracy (%)": round(acc, 2),
            "Macro F1 (%)": round(macro_f1, 2),
            "Weighted F1 (%)": round(weighted_f1, 2)
        })

    if not results:
        print("❌ Karşılaştırılacak model ağırlığı bulunamadı!")
        return

    df = pd.DataFrame(results)
    csv_path = reports_dir / "5_model_scientific_comparison.csv"
    df.to_csv(csv_path, index=False)

    print("\n" + "=" * 75)
    print("📊 5 MODEL AKADEMİK KARŞILAŞTIRMA TABLOSU:")
    print("=" * 75)
    print(df.to_string(index=False))
    print(f"\n💾 CSV Kaydedildi: {csv_path}")

    # Grafik Çiz
    plt.figure(figsize=(10, 5))
    sns.barplot(data=df, x="Model", y="Accuracy (%)", palette="viridis")
    plt.title("5 Farklı Mimarinin Test Seti Doğruluk (Accuracy) Kıyaslaması", fontsize=13, fontweight="bold")
    plt.ylim(70, 100)
    for index, row in df.iterrows():
        plt.text(index, row["Accuracy (%)"] + 0.5, f"%{row['Accuracy (%)']}", ha='center', fontweight='bold')
    plt.tight_layout()
    chart_path = reports_dir / "5_model_accuracy_chart.png"
    plt.savefig(chart_path, dpi=200)
    plt.close()
    print(f"📈 Karşılaştırma grafiği kaydedildi: {chart_path}")

if __name__ == "__main__":
    main()