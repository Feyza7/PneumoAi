# PneumoAi

Göğüs röntgeni (Chest X-Ray) görüntülerinden 5 sınıflı pnömoni ve solunum yolu bulgularını sınıflandırmaya yönelik derin öğrenme ve Grad-CAM destekli prototip.

## Sınıflar
- Normal
- Bacterial Pneumonia
- Viral Pneumonia
- COVID-19
- Tuberculosis

## Öne Çıkan Özellikler
- **Ön işleme:** CLAHE kontrast iyileştirme hattı
- **Model karşılaştırması:** ResNet-50, DenseNet-121, EfficientNet-B3, ConvNeXt-Tiny ve ViT-B/16 (ConvNeXt-Tiny ile %89,15 test doğruluğu)
- **Açıklanabilirlik:** Grad-CAM ısı haritaları
- **Arayüz ve kayıt:** Streamlit tabanlı uygulama ve SQLite kayıt altyapısı

## Klasör Yapısı
- `src/` — Veri yükleme, ön işleme, eğitim ve çıkarım modülleri
- `notebooks/` — Deney ve değerlendirme not defterleri
- `reports/` — Metrikler, tablolar ve görsel çıktılar
- `app.py` — Streamlit arayüzü
- `requirements.txt` — Python bağımlılıkları

## Kurulum ve Çalıştırma
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
