# src/report_generator.py

import os
from datetime import datetime
from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

ROOT_DIR = Path(__file__).resolve().parent.parent
from src.report_llm import PATHOLOGY_INFO

def generate_pdf_report(patient_id: str, predicted_class: str, confidence: float, 
                        model_used: str, lesion_location: str, original_img_path: str, 
                        gradcam_img_path: str, output_pdf_path: str):
    
    doc = SimpleDocTemplate(str(output_pdf_path), pagesize=letter, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()
    
    title_style = ParagraphStyle(
        'TitleStyle', parent=styles['Heading1'], fontSize=17, textColor=colors.HexColor("#1A365D"), spaceAfter=10, alignment=1
    )
    body_style = ParagraphStyle(
        'BodyStyle', parent=styles['Normal'], fontSize=9, leading=13, textColor=colors.HexColor("#2D3748")
    )
    
    elements = []
    elements.append(Paragraph("🏥 PNEUMOAI - RESMİ RADYOLOJİ ÖN RAPORU", title_style))
    elements.append(Spacer(1, 8))
    
    info_data = [
        [Paragraph("<b>Protokol / Hasta ID:</b>", body_style), Paragraph(str(patient_id), body_style)],
        [Paragraph("<b>Rapor Tarihi:</b>", body_style), Paragraph(datetime.now().strftime("%d.%m.%Y - %H:%M"), body_style)],
        [Paragraph("<b>Kullanılan YZ Modeli:</b>", body_style), Paragraph(str(model_used), body_style)],
        [Paragraph("<b>Ön Tanı Sınıfı:</b>", body_style), Paragraph(f"<b><font color='#C53030'>{predicted_class}</font></b>", body_style)],
        [Paragraph("<b>Güven Skoru:</b>", body_style), Paragraph(f"%{confidence*100:.2f}", body_style)],
        [Paragraph("<b>Lezyon Odak Bölgesi:</b>", body_style), Paragraph(str(lesion_location), body_style)]
    ]
    t_info = Table(info_data, colWidths=[150, 370])
    t_info.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#F7FAFC")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E0")),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
    ]))
    elements.append(t_info)
    elements.append(Spacer(1, 10))
    
    if os.path.exists(original_img_path) and os.path.exists(gradcam_img_path):
        img_orig = RLImage(original_img_path, width=210, height=210)
        img_cam = RLImage(gradcam_img_path, width=210, height=210)
        t_imgs = Table([
            [Paragraph("<b>Orijinal Göğüs Röntgeni</b>", body_style), Paragraph("<b>Grad-CAM Lezyon Odak Haritası</b>", body_style)],
            [img_orig, img_cam]
        ], colWidths=[260, 260])
        t_imgs.setStyle(TableStyle([
            ('ALIGN', (0,0), (-1,-1), 'CENTER'),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('BOTTOMPADDING', (0,0), (-1,-1), 6),
        ]))
        elements.append(t_imgs)
        elements.append(Spacer(1, 10))

    info = PATHOLOGY_INFO.get(predicted_class, PATHOLOGY_INFO["Normal"])
    elements.append(Paragraph("<b>RADYOLOJİK DEĞERLENDİRME VE BULGULAR:</b>", ParagraphStyle('Sub', parent=body_style, fontName='Helvetica-Bold', fontSize=10, textColor=colors.HexColor("#2B6CB0"))))
    elements.append(Spacer(1, 3))
    elements.append(Paragraph(f"<b>Patern:</b> {info['patern']}<br/>{info['bulgular']}<br/>Grad-CAM analizinde aktivasyon odağının <b>'{lesion_location}'</b> üzerinde yoğunlaştığı tespit edilmiştir.", body_style))
    elements.append(Spacer(1, 6))

    elements.append(Paragraph("<b>AYIRICI TANI VE KLİNİK ÖNERİ:</b>", ParagraphStyle('Sub2', parent=body_style, fontName='Helvetica-Bold', fontSize=10, textColor=colors.HexColor("#2B6CB0"))))
    elements.append(Spacer(1, 3))
    elements.append(Paragraph(f"{info['ayirici_tani']}<br/>Bulguların ateş, lökosit, CRP ve oksijen satürasyonu ile korele edilmesi ve hekim onayı önerilir.", body_style))
    elements.append(Spacer(1, 10))

    disclaimer = ("<font size=7.5 color='#718096'><b>YASAL BİLGİLENDİRME:</b> Bu belge PneumoAI Derin Öğrenme Karar Destek Sistemi tarafından "
                  "ön triyaj amacıyla üretilmiştir. Kesin tanı yerine geçmez; uzman hekim kontrolü şarttır.</font>")
    elements.append(Paragraph(disclaimer, body_style))

    doc.build(elements)
    return str(output_pdf_path)