# src/data_utils.py

import os
import shutil
import random
from pathlib import Path
from PIL import Image
import pandas as pd
from collections import Counter

# ============================================================
# YAPILANDIRMA
# ============================================================
RAW_DIR = Path(r"D:\bilgisayar muhendisligi dersler\PneumoAI\data\raw")
PROCESSED_DIR = Path("data/processed")
TARGET_SIZE = (224, 224)  # Model girişi için standart boyut
SEED = 42
SPLIT_RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}

CLASSES = [
    "normal",
    "pneumonia_bacterial",
    "pneumonia_viral",
    "covid19",
    "tuberculosis"
]

random.seed(SEED)


def create_directory_structure():
    """Çıkış klasör yapısını oluşturur."""
    for split in ["train", "val", "test"]:
        for cls in CLASSES:
            (PROCESSED_DIR / split / cls).mkdir(parents=True, exist_ok=True)
    print("✅ Klasör yapısı oluşturuldu.")


# ──────────────────────────────────────────────────────────
# VERİ SETİ 1: Chest X-Ray Images (Pneumonia) — Kaggle
# ──────────────────────────────────────────────────────────
# Gerçek yapı:
#   chest_xray/
#   ├── train/
#   │   ├── NORMAL/          → normal sınıfı
#   │   └── PNEUMONIA/       → dosya adında "bacteria" veya "virus" geçer
#   ├── val/  (aynı yapı)
#   └── test/ (aynı yapı)
#
# Dosya adı örnekleri:
#   person1_bacteria_1.jpeg   → pneumonia_bacterial
#   person1_virus_1.jpeg      → pneumonia_viral
# ──────────────────────────────────────────────────────────
def collect_chest_xray():
    """
    Chest X-Ray veri setinden bakteriyel/viral pnömoni ve normal
    görüntüleri toplar. Bakteriyel/viral ayrımı DOSYA ADINDAN yapılır.
    """
    source = RAW_DIR / "chest_xray"
    images = {"normal": [], "pneumonia_bacterial": [], "pneumonia_viral": []}
    
    for split_folder in ["train", "val", "test"]:
        # ── Normal görüntüler ──
        normal_dir = source / split_folder / "NORMAL"
        if normal_dir.exists():
            for img_path in normal_dir.glob("*.*"):
                if img_path.suffix.lower() in [".jpeg", ".jpg", ".png"]:
                    images["normal"].append(img_path)
        
        # ── Pnömoni görüntüleri ──
        # Dosya adında "bacteria" → bakteriyel, "virus" → viral
        pneumonia_dir = source / split_folder / "PNEUMONIA"
        if pneumonia_dir.exists():
            for img_path in pneumonia_dir.glob("*.*"):
                if img_path.suffix.lower() in [".jpeg", ".jpg", ".png"]:
                    filename = img_path.name.lower()
                    if "bacteria" in filename:
                        images["pneumonia_bacterial"].append(img_path)
                    elif "virus" in filename:
                        images["pneumonia_viral"].append(img_path)
                    else:
                        # Etiket belirsizse bakteriyel olarak kabul et
                        images["pneumonia_bacterial"].append(img_path)
    
    print(f"📁 Chest X-Ray → Normal: {len(images['normal'])}, "
          f"Bakteriyel: {len(images['pneumonia_bacterial'])}, "
          f"Viral: {len(images['pneumonia_viral'])}")
    return images


# ──────────────────────────────────────────────────────────
# VERİ SETİ 2: COVID-19 Radiography Database — Kaggle
# ──────────────────────────────────────────────────────────
# Gerçek yapı:
#   covid19-radiography-database/
#   ├── COVID/                  → covid19 sınıfı (görüntüler + masks)
#   ├── Lung_Opacity/           → kullanılmayacak (farklı patoloji)
#   ├── Normal/                 → ek normal görüntüler (isteğe bağlı)
#   ├── Viral Pneumonia/        → ek viral pnömoni (isteğe bağlı)
#   ├── COVID.metadata.xlsx
#   ├── Lung_Opacity.metadata.xlsx
#   ├── Normal.metadata.xlsx
#   ├── Viral Pneumonia.metadata.xlsx
#   └── README.md.txt
#
# Her klasörün içinde "images/" ve "masks/" alt klasörleri olabilir.
# Sadece "images/" klasöründeki dosyalar alınacak.
# ──────────────────────────────────────────────────────────
def collect_covid19():
    """
    COVID-19 Radiography Database'den:
      - COVID/ → covid19 sınıfı
      - Viral Pneumonia/ → ek viral pnömoni (chest_xray ile birleştirilecek)
      - Normal/ → ek normal görüntü (isteğe bağlı)
      - Lung_Opacity/ → KULLANILMIYOR
    """
    source = RAW_DIR / "covid19-radiography-database"
    
    # Alternatif klasör adları dene
    if not source.exists():
        source = RAW_DIR / "covid19"
    if not source.exists():
        source = RAW_DIR / "COVID-19_Radiography_Dataset"
    
    result = {"covid19": [], "viral_pneumonia_extra": [], "normal_extra": []}
    
    # ── COVID görüntüleri ──
    for covid_dir in [source / "COVID" / "images", source / "COVID"]:
        if covid_dir.exists():
            for img_path in covid_dir.glob("*.*"):
                if img_path.suffix.lower() in [".jpeg", ".jpg", ".png"]:
                    result["covid19"].append(img_path)
            break
    
    # ── Viral Pneumonia (ek veri) ──
    for vp_dir in [source / "Viral Pneumonia" / "images", source / "Viral Pneumonia"]:
        if vp_dir.exists():
            for img_path in vp_dir.glob("*.*"):
                if img_path.suffix.lower() in [".jpeg", ".jpg", ".png"]:
                    result["viral_pneumonia_extra"].append(img_path)
            break
    
    # ── Normal (ek veri) ──
    for normal_dir in [source / "Normal" / "images", source / "Normal"]:
        if normal_dir.exists():
            for img_path in normal_dir.glob("*.*"):
                if img_path.suffix.lower() in [".jpeg", ".jpg", ".png"]:
                    result["normal_extra"].append(img_path)
            break
    
    print(f"📁 COVID-19 Radiography → COVID: {len(result['covid19'])}, "
          f"Viral Pneumonia (ek): {len(result['viral_pneumonia_extra'])}, "
          f"Normal (ek): {len(result['normal_extra'])}")
    return result


# ──────────────────────────────────────────────────────────
# VERİ SETİ 3: Tuberculosis (TB) Chest X-Ray — Kaggle
# ──────────────────────────────────────────────────────────
# Gerçek yapı:
#   tuberculosis-tb-chest-xray-dataset/
#   ├── Normal/                 → normal akciğer (ek normal veri)
#   ├── Tuberculosis/           → tüberküloz sınıfı
#   ├── Normal.metadata.xlsx
#   ├── Tuberculosis.metadata.xlsx
#   └── README.md.txt
# ──────────────────────────────────────────────────────────
def collect_tuberculosis():
    """
    TB veri setinden:
      - Tuberculosis/ → tuberculosis sınıfı
      - Normal/ → ek normal görüntü (isteğe bağlı)
    """
    source = RAW_DIR / "tuberculosis"
    
    # Alternatif klasör adları
    if not source.exists():
        source = RAW_DIR / "tuberculosis-tb-chest-xray-dataset"
    
    result = {"tuberculosis": [], "normal_extra": []}
    
    # ── Tüberküloz görüntüleri ──
    tb_dir = source / "Tuberculosis"
    if tb_dir.exists():
        for img_path in tb_dir.glob("*.*"):
            if img_path.suffix.lower() in [".jpeg", ".jpg", ".png"]:
                result["tuberculosis"].append(img_path)
    
    # ── Normal (ek veri) ──
    normal_dir = source / "Normal"
    if normal_dir.exists():
        for img_path in normal_dir.glob("*.*"):
            if img_path.suffix.lower() in [".jpeg", ".jpg", ".png"]:
                result["normal_extra"].append(img_path)
    
    print(f"📁 TB Dataset → Tüberküloz: {len(result['tuberculosis'])}, "
          f"Normal (ek): {len(result['normal_extra'])}")
    return result


def validate_image(img_path):
    """Görüntünün geçerli olup olmadığını kontrol eder."""
    try:
        with Image.open(img_path) as img:
            img.verify()
        return True
    except Exception:
        return False


def preprocess_and_copy(src_path, dst_path):
    """
    Görüntüyü yeniden boyutlandır, gri tonlamaya çevir 
    ve hedef klasöre kopyala.
    """
    try:
        with Image.open(src_path) as img:
            # Gri tonlamaya çevir (röntgenler zaten gri)
            img = img.convert("L")
            # Yeniden boyutlandır
            img = img.resize(TARGET_SIZE, Image.LANCZOS)
            # Kaydet
            img.save(dst_path, "JPEG", quality=95)
        return True
    except Exception as e:
        print(f"⚠️ Hata ({src_path.name}): {e}")
        return False


def split_and_save(images_dict):
    """
    Tüm sınıfların görüntülerini train/val/test olarak böl
    ve işleyerek kaydet.
    """
    stats = {split: Counter() for split in ["train", "val", "test"]}
    errors = 0
    
    for class_name, image_paths in images_dict.items():
        # Karıştır
        random.shuffle(image_paths)
        
        # Geçerli görüntüleri filtrele
        valid_paths = [p for p in image_paths if validate_image(p)]
        invalid_count = len(image_paths) - len(valid_paths)
        if invalid_count > 0:
            print(f"⚠️ {class_name}: {invalid_count} bozuk görüntü atlandı")
        
        # Böl
        n = len(valid_paths)
        n_train = int(n * SPLIT_RATIOS["train"])
        n_val = int(n * SPLIT_RATIOS["val"])
        
        splits = {
            "train": valid_paths[:n_train],
            "val": valid_paths[n_train:n_train + n_val],
            "test": valid_paths[n_train + n_val:]
        }
        
        # Kopyala ve işle
        for split_name, paths in splits.items():
            for i, src_path in enumerate(paths):
                dst_filename = f"{class_name}_{i:05d}.jpg"
                dst_path = PROCESSED_DIR / split_name / class_name / dst_filename
                
                if preprocess_and_copy(src_path, dst_path):
                    stats[split_name][class_name] += 1
                else:
                    errors += 1
    
    return stats, errors


def generate_summary(stats):
    """Veri seti özet tablosunu oluşturur."""
    print("\n" + "=" * 65)
    print("📊 VERİ SETİ ÖZETİ")
    print("=" * 65)
    print(f"{'Sınıf':<25} {'Train':>8} {'Val':>8} {'Test':>8} {'Toplam':>8}")
    print("-" * 65)
    
    totals = Counter()
    for cls in CLASSES:
        train_n = stats["train"][cls]
        val_n = stats["val"][cls]
        test_n = stats["test"][cls]
        total = train_n + val_n + test_n
        totals["train"] += train_n
        totals["val"] += val_n
        totals["test"] += test_n
        print(f"{cls:<25} {train_n:>8} {val_n:>8} {test_n:>8} {total:>8}")
    
    print("-" * 65)
    grand = totals["train"] + totals["val"] + totals["test"]
    print(f"{'TOPLAM':<25} {totals['train']:>8} {totals['val']:>8} "
          f"{totals['test']:>8} {grand:>8}")
    print("=" * 65)
    
    # CSV olarak da kaydet
    rows = []
    for cls in CLASSES:
        rows.append({
            "class": cls,
            "train": stats["train"][cls],
            "val": stats["val"][cls],
            "test": stats["test"][cls]
        })
    df = pd.DataFrame(rows)
    df.to_csv(PROCESSED_DIR / "dataset_summary.csv", index=False)
    print("💾 Özet kaydedildi: data/processed/dataset_summary.csv")


# ============================================================
# ANA FONKSİYON
# ============================================================
def main():
    print("🚀 Veri toplama ve birleştirme başlıyor...\n")
    
    # 1) Klasör yapısı
    create_directory_structure()
    
    # 2) Verileri topla
    chest_data = collect_chest_xray()
    covid_data = collect_covid19()
    tb_data = collect_tuberculosis()
    
    # 3) Tek sözlükte birleştir
    # Normal sınıfı: Chest X-Ray normal + (isteğe bağlı) diğer setlerden
    # Not: COVID ve TB setlerindeki normal görüntüleri eklemek
    # sınıf dengesini iyileştirebilir
    normal_all = chest_data["normal"]
    # İsteğe bağlı: Diğer setlerden ek normal ekle (yorum satırını kaldır)
    # normal_all += covid_data["normal_extra"]
    # normal_all += tb_data["normal_extra"]
    
    # Viral pnömoni: Chest X-Ray + COVID setindeki Viral Pneumonia
    viral_all = chest_data["pneumonia_viral"]
    # İsteğe bağlı: COVID setindeki viral pnömoniyi de ekle
    # viral_all += covid_data["viral_pneumonia_extra"]
    
    all_images = {
        "normal": normal_all,
        "pneumonia_bacterial": chest_data["pneumonia_bacterial"],
        "pneumonia_viral": viral_all,
        "covid19": covid_data["covid19"],
        "tuberculosis": tb_data["tuberculosis"]
    }
    
    # 4) Toplam sayıları göster
    print("\n📊 Toplanan görüntü sayıları:")
    for cls, imgs in all_images.items():
        print(f"   {cls:<25} → {len(imgs):>6} görüntü")
    
    # 5) Böl ve kaydet
    print("\n🔄 Görüntüler işleniyor ve kaydediliyor...")
    stats, errors = split_and_save(all_images)
    
    # 6) Özet
    generate_summary(stats)
    if errors > 0:
        print(f"\n⚠️ {errors} görüntü işlenemedi.")
    print("\n✅ Veri toplama ve birleştirme tamamlandı!")


if __name__ == "__main__":
    main()