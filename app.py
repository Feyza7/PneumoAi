# app.py

import sys
import tempfile
from pathlib import Path
import cv2
import torch
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent
sys.path.append(str(ROOT_DIR))

from src.config import BASE_DIR, DEVICE, CLASSES
from src.augmentations import get_transforms
from src.evaluate import load_trained_model, CLASS_NAMES_TR
from src.super_ensemble import SuperEnsemble
from src.gradcam import GradCAM, overlay_heatmap_on_image, get_target_layer
from src.report_llm import detect_lesion_location
from src.report_generator import generate_pdf_report
from src.database import save_analysis, get_history_df, init_db

init_db()

st.set_page_config(
    page_title="PneumoAI - Klinik Karar Destek Platformu",
    page_icon="🫁",
    layout="wide"
)

# Modelleri Önbelleğe Al
@st.cache_resource
def load_all_models():
    models_dir = BASE_DIR / "models"
    model_keys = ["convnext_tiny", "efficientnet_b3", "densenet121", "vit_b_16", "resnet50"]
    loaded = {}
    for key in model_keys:
        pth = models_dir / f"best_{key}.pth"
        if pth.exists():
            loaded[key] = load_trained_model(key, pth)
    return loaded

models_dict = load_all_models()

# Ana Başlık
st.title("🫁 PneumoAI — Klinik Karar Destek Platformu")
st.markdown("5 Derin Öğrenme Mimarisi, **Süper Ensemble Oylama**, **Grad-CAM Açıklanabilirlik** ve **Toplu Triyaj Sistemi**")
st.markdown("---")

# 3 Sekmeli Arayüz (Tabs)
tab1, tab2, tab3 = st.tabs(["🔬 Tekil Röntgen Analizi & Grad-CAM", "📂 Toplu Analiz & Acil Triyaj", "📈 Hasta Geçmişi & İstatistikler"])

# ==============================================================================
# SEKME 1: TEKİL ANALİZ & GRAD-CAM
# ==============================================================================
with tab1:
    col1, col2 = st.columns([1, 1.2])

    with col1:
        st.subheader("📤 Röntgen Yükleme ve Ayarlar")
        model_options = [
            "🌟 Süper Ensemble (5 Model Oylaması - Önerilen)",
            "ConvNeXt-Tiny (En Yüksek Tekil Başarı - %89.15)",
            "DenseNet-121 (Medikal Standart - %88.04)",
            "EfficientNet-B3 (Ölçekli CNN - %88.95)",
            "ViT-B/16 (Vision Transformer - %87.97)",
            "ResNet-50 (Klasik CNN - %86.41)"
        ]
        model_choice = st.selectbox("Yapay Zeka Modeli Seçin:", options=model_options)
        patient_id = st.text_input("Protokol / Hasta ID:", value="PNM-2026-1042")
        uploaded_file = st.file_uploader("Bir Göğüs Röntgeni Seçin (JPG / PNG):", type=["jpg", "jpeg", "png"], key="single_uploader")

        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Analize Gönderilen Röntgen", use_container_width=True)

    with col2:
        if uploaded_file is not None:
            st.subheader("🔬 Yapay Zeka Teşhis ve Rapor Paneli")

            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_orig:
                image.save(tmp_orig.name)
                tmp_orig_path = tmp_orig.name

            transform = get_transforms(split="val")
            img_np = np.array(image.convert("L"))
            img_np = cv2.resize(img_np, (224, 224), interpolation=cv2.INTER_AREA)
            img_rgb = cv2.cvtColor(img_np, cv2.COLOR_GRAY2RGB)
            tensor = transform(image=img_rgb)["image"].unsqueeze(0).to(DEVICE)

            with st.spinner("Modeller analiz ediyor ve Grad-CAM üretiliyor..."):
                if "Süper Ensemble" in model_choice:
                    ensemble = SuperEnsemble(models_dict)
                    probs = ensemble.predict_probs(tensor).cpu().numpy()[0]
                    cam_model = models_dict.get("convnext_tiny", list(models_dict.values())[0])
                    cam_model_name = "convnext_tiny"
                    model_label = "Süper Ensemble (5 Model)"
                else:
                    if "ConvNeXt" in model_choice: key = "convnext_tiny"
                    elif "DenseNet" in model_choice: key = "densenet121"
                    elif "EfficientNet" in model_choice: key = "efficientnet_b3"
                    elif "ViT" in model_choice: key = "vit_b_16"
                    else: key = "resnet50"

                    cam_model = models_dict[key]
                    cam_model_name = key
                    model_label = key.upper()
                    with torch.no_grad():
                        out = cam_model(tensor)
                        probs = torch.softmax(out, dim=1).cpu().numpy()[0]

                pred_idx = int(np.argmax(probs))
                confidence = float(probs[pred_idx])
                pred_class = CLASS_NAMES_TR[pred_idx]

                # Grad-CAM Haritası
                target_layer = get_target_layer(cam_model, cam_model_name)
                gradcam = GradCAM(cam_model, target_layer)
                cam, _, _ = gradcam.generate_heatmap(tensor, target_class=pred_idx)
                orig_disp, overlay_disp = overlay_heatmap_on_image(tmp_orig_path, cam)
                location = detect_lesion_location(cam) if pred_class != "Normal" else "Parankim Homojen"

                # Veritabanına kaydet
                save_analysis(patient_id, model_label, pred_class, confidence, location)

            # Teşhis Kartı
            # 🛡️ Klinik Güven Eşiği Kontrolü (Threshold = %50)
            if confidence < 0.50:
                st.warning(f"""
                ⚠️ **MODEL KARARSIZ / DÜŞÜK GÜVEN SEVİYESİ (%{confidence*100:.1f})**  
                En yüksek olasılık klinik güven eşiğinin (%50) altında kaldı.  
                Yapay zeka sınıflar arasında ayrım yapamadı; çekim açısı, parlama veya cihaz kalibrasyon farkı nedeniyle **otomatik ön tanı konulamaz.**  
                *Lütfen orijinal dijital PA grafiği ile uzman bir hekime danışınız.*
                """)
            else:
                # Güven %50 ve üzerindeyse normal renkli kart gösterilir
                color = "#27ae60" if pred_class == "Normal" else "#c0392b"
                st.markdown(f"""
                <div style="background-color: {color}15; border-left: 6px solid {color}; padding: 15px; border-radius: 6px;">
                    <h3 style="margin:0; color: {color};">Ön Tanı: {pred_class}</h3>
                    <p style="margin:5px 0 0 0; font-size: 16px;">Güven Seviyesi: <b>%{confidence*100:.2f}</b> | Odak: <b>{location}</b></p>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.write("📊 **Tüm Sınıfların Olasılık Dağılımı:**")
            for cls_name, prob in zip(CLASS_NAMES_TR, probs):
                st.progress(float(prob), text=f"{cls_name}: %{prob*100:.2f}")

            # Grad-CAM Gösterimi
            st.markdown("---")
            st.write("🔥 **Grad-CAM Karar Bölgesi Haritası:**")
            st.image(overlay_disp, caption=f"Odaklanılan Bölge: {location}", use_container_width=True)

            # PDF Üret ve İndir
            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_cam:
                Image.fromarray(overlay_disp).save(tmp_cam.name)
                tmp_cam_path = tmp_cam.name

            reports_dir = BASE_DIR / "reports" / "generated_reports"
            reports_dir.mkdir(parents=True, exist_ok=True)
            pdf_path = reports_dir / f"Rapor_{patient_id}_{pred_class}.pdf"

            generate_pdf_report(
                patient_id=patient_id,
                predicted_class=pred_class,
                confidence=confidence,
                model_used=model_label,
                lesion_location=location,
                original_img_path=tmp_orig_path,
                gradcam_img_path=tmp_cam_path,
                output_pdf_path=str(pdf_path)
            )

            with open(pdf_path, "rb") as f:
                st.download_button(
                    label="📄 Resmi PDF Radyoloji Raporunu İndir",
                    data=f.read(),
                    file_name=pdf_path.name,
                    mime="application/pdf"
                )
        else:
            st.info("👈 Analiz başlatmak için sol taraftan bir göğüs röntgeni yükleyin.")

# ==============================================================================
# SEKME 2: TOPLU ANALİZ (BATCH PROCESSING) & ACİL TRİYAJ
# ==============================================================================
with tab2:
    st.subheader("📂 Toplu Röntgen Analizi ve Aciliyet Triyajı")
    st.markdown("Aynı anda birden fazla göğüs röntgeni yükleyerek klinik aciliyet listesi oluşturun.")

    batch_files = st.file_uploader("Birden Fazla Röntgen Seçin:", type=["jpg", "jpeg", "png"], accept_multiple_files=True, key="batch_uploader")

    if batch_files:
        st.write(f"📥 **{len(batch_files)} adet röntgen işleniyor...**")
        transform = get_transforms(split="val")
        ensemble = SuperEnsemble(models_dict)
        results = []

        progress_bar = st.progress(0)
        for i, bfile in enumerate(batch_files):
            img = Image.open(bfile).convert("L")
            img_np = cv2.resize(np.array(img), (224, 224), interpolation=cv2.INTER_AREA)
            img_rgb = cv2.cvtColor(img_np, cv2.COLOR_GRAY2RGB)
            tensor = transform(image=img_rgb)["image"].unsqueeze(0).to(DEVICE)

            probs = ensemble.predict_probs(tensor).cpu().numpy()[0]
            pred_idx = int(np.argmax(probs))
            conf = float(probs[pred_idx])
            pred_class = CLASS_NAMES_TR[pred_idx]

            # Triyaj Önceliği
            priority = "🚨 Yüksek" if pred_class in ["COVID-19", "Tüberküloz"] else ("⚠️ Orta" if pred_class in ["Bakteriyel", "Viral"] else "🟢 Düşük")

            results.append({
                "Dosya Adı": bfile.name,
                "Ön Tanı": pred_class,
                "Güven (%)": round(conf * 100, 2),
                "Triyaj Önceliği": priority
            })
            progress_bar.progress((i + 1) / len(batch_files))

        df_batch = pd.DataFrame(results)
        # Önceliğe göre sırala
        st.success("✅ Toplu analiz tamamlandı!")
        st.dataframe(df_batch, use_container_width=True)

# ==============================================================================
# SEKME 3: HASTA GEÇMİŞİ & İSTATİSTİKLER (SQLITE)
# ==============================================================================
with tab3:
    st.subheader("📈 Klinik Hasta Geçmişi ve Analiz İstatistikleri")
    
    df_hist = get_history_df()
    if not df_hist.empty:
        col_m1, col_m2, col_m3 = st.columns(3)
        col_m1.metric("Toplam Analiz Edilen Hasta", len(df_hist))
        col_m2.metric("En Sık Rastlanan Tanı", df_hist["predicted_class"].mode()[0])
        col_m3.metric("Ortalama Model Güveni", f"%{df_hist['confidence'].mean()*100:.1f}")

        st.markdown("---")
        st.write("📋 **Son Yapılan Klinik İncelemeler:**")
        st.dataframe(df_hist, use_container_width=True)

        # Dağılım Grafiği
        st.markdown("---")
        st.write("📊 **Klinik Tanı Dağılımı:**")
        st.bar_chart(df_hist["predicted_class"].value_counts())
    else:
        st.info("Henüz kaydedilmiş hasta analizi bulunmuyor. Sekme 1'den analiz yaptıkça kayıtlar buraya eklenecektir.")