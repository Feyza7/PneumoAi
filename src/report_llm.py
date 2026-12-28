# src/report_llm.py

import os
from datetime import datetime
from pathlib import Path
import numpy as np

# İsteğe bağlı LLM desteği (Google Gemini)
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

# Anatomik Akciğer Bölgeleri (224x224 koordinat haritası)
def detect_lesion_location(cam_heatmap: np.ndarray) -> str:
    """
    Grad-CAM ısı haritasının en yoğun pikseline göre
    akciğer bölgesini (lob/zon) otomatik belirler.
    """
    if cam_heatmap is None:
        return "Yaygın parankimal sahada"

    max_idx = np.unravel_index(np.argmax(cam_heatmap), cam_heatmap.shape)
    y, x = max_idx  # y: dikey (0-224), x: yatay (0-224)

    # Yatay ayrım (Röntgen görüntüsünde sol taraf hastanın sağıdır)
    laterality = "Sağ hemitoraks" if x < 112 else "Sol hemitoraks"
    
    # Dikey ayrım (Üst, Orta, Alt Zon)
    if y < 75:
        zone = "üst zon / apikal bölge"
    elif y < 150:
        zone = "orta zon / parahiler bölge"
    else:
        zone = "alt lob / bazal bölge"

    return f"{laterality} {zone}"

# Tıbbi Patoloji Sözlüğü
PATHOLOGY_INFO = {
    "Normal": {
        "patern": "Fizyolojik Havalanma",
        "bulgular": "Her iki akciğer parankiminde aktif infiltrasyon veya konsolidasyon saptanmamıştır. Kardiyotorasik oran normaldir. Diyafragma kubbeleri ve sinüsler açıktır.",
        "ayirici_tani": "Klinik semptom yoksa kontrol grafisi gerekmez."
    },
    "Bakteriyel": {
        "patern": "Lober / Segmental Konsolidasyon",
        "bulgular": "Hava bronkogramlarının eşlik edebileceği dansite artışı, segmental opasifikasyon ve fokal konsolidasyon alanı izlenmektedir.",
        "ayirici_tani": "Viral pnömoni ve lober atelektazi ile ayırıcı tanı yapılmalıdır. Bakteriyel etiyoloji ön plandadır."
    },
    "Viral": {
        "patern": "İnterstisyel İnfiltrasyon",
        "bulgular": "Peribronşiyal kalınlaşma, yamalı interstisyel gölgelenmeler ve bronkovasküler izlerde belirginleşme dikkati çekmektedir.",
        "ayirici_tani": "Erken evre atipik pnömoni ve diğer viral ajanlar (İnfluenza vb.) düşünülmelidir."
    },
    "COVID-19": {
        "patern": "Bilateral Periferik Buzlu Cam (Ground-Glass)",
        "bulgular": "Özellikle subplevral ve bazal ağırlıklı periferik yamalı buzlu cam opasiteleri ve interstisyel retikülasyon izlenmektedir.",
        "ayirici_tani": "Diğer viral pnömoniler ve organize pnömoni ile benzerlik gösterebilir; epidemiyolojik öykü ve RT-PCR korelasyonu şarttır."
    },
    "Tüberküloz": {
        "patern": "Apikal / Üst Lob Kavitasyon ve Fibronodüler Tutulum",
        "bulgular": "Özellikle apikoposterior segmentlerde konsolidasyon, asiner nodüller ve kaviter lezyon şüphesi oluşturan lüsensiler izlenmektedir.",
        "ayirici_tani": "Kaviter mantar enfeksiyonları ve malignite dışlanmalı; balgam ARB testi önerilir."
    }
}

class MedicalReportGenerator:
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.llm_enabled = False

        if GEMINI_AVAILABLE and self.api_key:
            try:
                genai.configure(api_key=self.api_key)
                self.model = genai.GenerativeModel("gemini-1.5-flash")
                self.llm_enabled = True
            except Exception as e:
                print(f"⚠️ Gemini bağlantısı kurulamadı: {e}. Şablon motoruna geçiliyor.")

    def generate_report(self, patient_id: str, predicted_class: str, confidence: float, 
                        model_name: str, cam_heatmap: np.ndarray = None) -> str:
        
        location = detect_lesion_location(cam_heatmap) if predicted_class != "Normal" else "Akciğer alanları homojen"
        info = PATHOLOGY_INFO.get(predicted_class, PATHOLOGY_INFO["Normal"])
        date_str = datetime.now().strftime("%d.%m.%Y - %H:%M")

        # 1. Aşama: Şablon Tabanlı Yapılandırılmış Ön Rapor
        base_report = f"""======================================================================
           TC SAĞLIK BİLİMLERİ - PNEUMOAI RADYOLOJİ ÖN RAPORU
======================================================================
Protokol No   : {patient_id}
İnceleme Adı  : PA Akciğer Grafisi (Göğüs Röntgeni)
Tarih / Saat  : {date_str}
Kullanılan YZ : {model_name}
----------------------------------------------------------------------
[KLİNİK ÖN TANI VE BULGULAR]
  Ön Tanı Sınıfı       : {predicted_class.upper()}
  Yapay Zeka Güveni    : %{confidence * 100:.2f}
  Lezyon Odak Bölgesi  : {location} (Grad-CAM Tespiti)
  Radyolojik Patern    : {info['patern']}

[RADYOLOJİK İNCELEME]
  {info['bulgular']}
  Isı haritası (Grad-CAM) analizinde karar odağının '{location}' üzerinde 
  yoğunlaştığı saptanmıştır.

[AYIRICI TANI & KLİNİK ÖNERİ]
  - {info['ayirici_tani']}
  - Hastanın klinik tablosu (ateş, lökositoz, CRP, oksijen satürasyonu) ile 
    korelasyonu ve uzman hekim kontrolü gereklidir.

----------------------------------------------------------------------
⚠️ YASAL BİLGİLENDİRME:
Bu rapor PneumoAI Derin Öğrenme Karar Destek Sistemi tarafından 
ön triyaj amacıyla üretilmiştir. Kesin tanı yerine geçmez.
======================================================================
"""

        # 2. Aşama: Eğer LLM aktifse, dili daha da zenginleştirilmiş uzman radyolog üslubuna çevir
        if self.llm_enabled:
            prompt = f"""
Sen uzman bir göğüs radyoloğusun. Aşağıdaki yapılandırılmış verileri kullanarak resmi, akıcı, tıbbi Türkçe terminolojiye tam uygun bir PA Akciğer Grafisi Raporu yaz.

Veriler:
- Hasta ID: {patient_id}
- Ön Tanı: {predicted_class} (Güven: %{confidence*100:.2f})
- Grad-CAM Odak Bölgesi: {location}
- Radyolojik Patern: {info['patern']}
- Temel Bulgular: {info['bulgular']}
- Ayırıcı Tanı: {info['ayirici_tani']}

Rapor şu başlıklardan oluşsun: TEKNİK, RADYOLOJİK BULGULAR, İZLENİM VE ÖNERİ.
En sona yasal karar destek uyarısını ekle.
"""
            try:
                response = self.model.generate_content(prompt)
                return response.text
            except Exception as e:
                print(f"⚠️ LLM üretim hatası: {e}. Standart şablon dönülüyor.")
                return base_report

        return base_report