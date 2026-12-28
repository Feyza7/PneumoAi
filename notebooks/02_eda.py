# notebooks/02_eda.py  (veya .ipynb)

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from PIL import Image
from collections import Counter

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 12

DATA_DIR = Path(r"D:\bilgisayar muhendisligi dersler\PneumoAI\data\processed")
EDA_DIR = Path(r"D:\bilgisayar muhendisligi dersler\PneumoAI\data\eda_outputs")
EDA_DIR.mkdir(exist_ok=True)

CLASSES = ["normal", "pneumonia_bacterial", "pneumonia_viral", "covid19", "tuberculosis"]
CLASS_LABELS_TR = {
    "normal": "Normal",
    "pneumonia_bacterial": "Zatürre\n(Bakteriyel)",
    "pneumonia_viral": "Zatürre\n(Viral)",
    "covid19": "COVID-19",
    "tuberculosis": "Tüberküloz"
}
COLORS = ["#2ecc71", "#e74c3c", "#e67e22", "#9b59b6", "#3498db"]


# ──────────────────────────────────────────────
# 1) Sınıf Dağılımı Grafiği
# ──────────────────────────────────────────────
def plot_class_distribution():
    """Her split için sınıf dağılımını çubuk grafikle gösterir."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    for idx, split in enumerate(["train", "val", "test"]):
        counts = []
        labels = []
        for cls in CLASSES:
            cls_dir = DATA_DIR / split / cls
            n = len(list(cls_dir.glob("*.jpg"))) if cls_dir.exists() else 0
            counts.append(n)
            labels.append(CLASS_LABELS_TR[cls])
        
        bars = axes[idx].bar(labels, counts, color=COLORS, edgecolor="black", linewidth=0.5)
        axes[idx].set_title(f"{split.upper()} Seti", fontsize=14, fontweight="bold")
        axes[idx].set_ylabel("Görüntü Sayısı")
        
        # Çubukların üstüne sayı yaz
        for bar, count in zip(bars, counts):
            axes[idx].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 10,
                          str(count), ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    plt.suptitle("📊 Sınıf Dağılımı", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(EDA_DIR / "class_distribution.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("✅ Sınıf dağılımı grafiği kaydedildi.")


# ──────────────────────────────────────────────
# 2) Örnek Görüntüler
# ──────────────────────────────────────────────
def plot_sample_images():
    """Her sınıftan 4 örnek görüntü gösterir."""
    fig, axes = plt.subplots(5, 4, figsize=(16, 20))
    
    for row, cls in enumerate(CLASSES):
        cls_dir = DATA_DIR / "train" / cls
        if not cls_dir.exists():
            continue
        images = list(cls_dir.glob("*.jpg"))[:4]
        
        for col, img_path in enumerate(images):
            img = Image.open(img_path)
            axes[row][col].imshow(img, cmap="gray")
            axes[row][col].axis("off")
            if col == 0:
                axes[row][col].set_title(CLASS_LABELS_TR[cls], fontsize=13,
                                         fontweight="bold", loc="left")
    
    plt.suptitle("🫁 Her Sınıftan Örnek Röntgen Görüntüleri",
                 fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(EDA_DIR / "sample_images.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("✅ Örnek görüntüler kaydedildi.")


# ──────────────────────────────────────────────
# 3) Piksel Yoğunluk Dağılımı
# ──────────────────────────────────────────────
def plot_pixel_distribution():
    """Her sınıf için piksel yoğunluk histogramını çizer."""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for cls, color in zip(CLASSES, COLORS):
        cls_dir = DATA_DIR / "train" / cls
        if not cls_dir.exists():
            continue
        
        # Rastgele 100 görüntüden örnekle
        images = list(cls_dir.glob("*.jpg"))
        sample = images[:min(100, len(images))]
        
        all_pixels = []
        for img_path in sample:
            img = np.array(Image.open(img_path).convert("L"))
            all_pixels.extend(img.flatten().tolist())
        
        ax.hist(all_pixels, bins=50, alpha=0.5, label=CLASS_LABELS_TR[cls].replace("\n", " "),
                color=color, density=True)
    
    ax.set_xlabel("Piksel Yoğunluğu (0-255)")
    ax.set_ylabel("Yoğunluk (Normalize)")
    ax.set_title("🔬 Sınıflara Göre Piksel Yoğunluk Dağılımı", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(EDA_DIR / "pixel_distribution.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("✅ Piksel dağılımı grafiği kaydedildi.")


# ──────────────────────────────────────────────
# 4) Görüntü Boyutu Analizi
# ──────────────────────────────────────────────
def analyze_image_sizes():
    """Ham verideki orijinal görüntü boyutlarını analiz eder."""
    sizes = []
    
    for cls in CLASSES:
        cls_dir = DATA_DIR / "train" / cls
        if not cls_dir.exists():
            continue
        for img_path in list(cls_dir.glob("*.jpg"))[:200]:
            with Image.open(img_path) as img:
                w, h = img.size
                sizes.append({"class": cls, "width": w, "height": h,
                              "aspect_ratio": w / h})
    
    df = pd.DataFrame(sizes)
    print("\n📐 Görüntü Boyutu İstatistikleri:")
    print(df.groupby("class")[["width", "height"]].describe().round(1))
    
    return df


# ──────────────────────────────────────────────
# 5) Sınıf Dengesizliği Raporu
# ──────────────────────────────────────────────
def report_imbalance():
    """Sınıf dengesizliğini analiz eder ve öneriler sunar."""
    counts = {}
    for cls in CLASSES:
        cls_dir = DATA_DIR / "train" / cls
        counts[cls] = len(list(cls_dir.glob("*.jpg"))) if cls_dir.exists() else 0
    
    max_count = max(counts.values())
    min_count = min(counts.values())
    ratio = max_count / min_count if min_count > 0 else float('inf')
    
    print("\n" + "=" * 50)
    print("⚖️ SINIF DENGESİZLİĞİ RAPORU")
    print("=" * 50)
    for cls, count in counts.items():
        bar = "█" * int(count / max_count * 30)
        print(f"  {CLASS_LABELS_TR[cls]:<20} {count:>6}  {bar}")
    
    print(f"\n  Dengesizlik oranı: {ratio:.1f}x")
    
    if ratio > 3:
        print("\n  ⚠️ YÜKSEK DENGESİZLİK TESPİT EDİLDİ!")
        print("  Önerilen çözümler:")
        print("    1. Azınlık sınıflarına Data Augmentation uygula")
        print("    2. Class weights kullan (model eğitiminde)")
        print("    3. Focal Loss kullan (Cross-Entropy yerine)")
        print("    4. Çoğunluk sınıfından undersampling yap")
    elif ratio > 1.5:
        print("\n  ⚡ ORTA DENGESİZLİK — Class weights yeterli olabilir")
    else:
        print("\n  ✅ Dengeli veri seti")
    
    return counts


# ──────────────────────────────────────────────
# 6) Ortalama Görüntüler
# ──────────────────────────────────────────────
def plot_mean_images():
    """Her sınıf için ortalama görüntüyü hesaplayıp gösterir."""
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    
    for idx, cls in enumerate(CLASSES):
        cls_dir = DATA_DIR / "train" / cls
        if not cls_dir.exists():
            continue
        
        images = list(cls_dir.glob("*.jpg"))[:200]
        arrays = []
        for img_path in images:
            img = np.array(Image.open(img_path).convert("L").resize((224, 224)))
            arrays.append(img)
        
        mean_img = np.mean(arrays, axis=0).astype(np.uint8)
        axes[idx].imshow(mean_img, cmap="gray")
        axes[idx].set_title(CLASS_LABELS_TR[cls], fontweight="bold")
        axes[idx].axis("off")
    
    plt.suptitle("👁️ Sınıfların Ortalama Görüntüleri", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "mean_images.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("✅ Ortalama görüntüler kaydedildi.")


# ──────────────────────────────────────────────
# ANA — Tüm EDA'yı Çalıştır
# ──────────────────────────────────────────────
if __name__ == "__main__":
    print("🔬 Keşifsel Veri Analizi (EDA) Başlıyor...\n")
    
    plot_class_distribution()
    plot_sample_images()
    plot_pixel_distribution()
    analyze_image_sizes()
    report_imbalance()
    plot_mean_images()
    
    print("\n✅ EDA tamamlandı! Tüm grafikler 'data/eda_outputs/' klasöründe.")