import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np

def get_transforms(split: str = "train", use_clahe: bool = True):
    """
    Eğitim, doğrulama ve test aşamaları için dönüşüm zinciri oluşturur.
    
    Tıbbi Notlar:
    - CLAHE: Akciğer dokusundaki buzlu cam (ground-glass) ve konsolidasyonları netleştirir.
    - VerticalFlip ASLA kullanılmaz (kalp soldadır, tepe-taban simetrisi yoktur).
    - HorizontalFlip kullanılabilir ancak anatomik simetri bozulmaması için düşük olasılıkla (p=0.3) tutulur.
    """
    transform_list = []
    
    # 1. CLAHE (Kontrast adaptasyonu)
    if use_clahe:
        transform_list.append(
            A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=1.0)
        )
    
    if split == "train":
        transform_list.extend([
            A.ShiftScaleRotate(
                shift_limit=0.05, 
                scale_limit=0.08, 
                rotate_limit=10, 
                border_mode=cv2.BORDER_CONSTANT, 
                p=0.5
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.1, 
                contrast_limit=0.1, 
                p=0.5
            ),
            A.HorizontalFlip(p=0.3),
        ])
    
    # Normalizasyon & Tensor Dönüşümü
    # Gri tonlama -> ImageNet modelleri için 3 kanala çoğaltma standardı
    transform_list.extend([
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        ToTensorV2()
    ])
    
    return A.Compose(transform_list)