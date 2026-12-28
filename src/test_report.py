# src/test_report.py

import sys
from pathlib import Path
import numpy as np

if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

from src.config import BASE_DIR, CLASSES
from src.report_llm import MedicalReportGenerator

def main():
    print("=" * 70)
    print("📝 PNEUMOAI - OTOMATİK TÜRKÇE RADYOLOJİ RAPORU TESTİ")
    print("=" * 70)

    reports_dir = BASE_DIR / "reports" / "sample_reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    generator = MedicalReportGenerator()  # API anahtarı yoksa kural/şablon motoru çalışır

    # 5 Sınıf için simüle edilmiş örnek vakalar
    test_cases = [
        ("PNM-2026-001", "Normal", 0.985, "Süper Ensemble", None),
        ("PNM-2026-002", "Bakteriyel", 0.924, "ConvNeXt-Tiny", np.zeros((224, 224))),
        ("PNM-2026-003", "Viral", 0.781, "DenseNet-121", np.zeros((224, 224))),
        ("PNM-2026-004", "COVID-19", 0.993, "Süper Ensemble", np.zeros((224, 224))),
        ("PNM-2026-005", "Tüberküloz", 0.976, "ViT-B/16", np.zeros((224, 224)))
    ]

    # Bakteriyel için sol alt lob odağı simüle et (y=180, x=160)
    test_cases[1][4][180, 160] = 1.0
    # COVID için periferik sağ alt lob odağı (y=170, x=40)
    test_cases[3][4][170, 40] = 1.0
    # TB için sağ apikal üst zon odağı (y=30, x=40)
    test_cases[4][4][30, 40] = 1.0

    for pid, cls_name, conf, model_name, cam in test_cases:
        print(f"\n📄 {cls_name} için Rapor Üretiliyor...")
        report_text = generator.generate_report(
            patient_id=pid,
            predicted_class=cls_name,
            confidence=conf,
            model_name=model_name,
            cam_heatmap=cam
        )

        # Ekrana yazdır
        print(report_text[:400] + "\n... [Rapor Devamı Dosyaya Kaydedildi]")

        # Dosyaya kaydet
        out_file = reports_dir / f"Rapor_{pid}_{cls_name}.txt"
        with open(out_file, "w", encoding="utf-8") as f:
            f.write(report_text)
        print(f"💾 Kaydedildi: {out_file.name}")

    print("\n🎉 6. Hafta: Otomatik Türkçe Rapor Modülü Başarıyla Tamamlandı!")

if __name__ == "__main__":
    main()