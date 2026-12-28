import cv2
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from src.config import DATA_DIR, CLASSES, CLASS_TO_IDX

class XRayDataset(Dataset):
    def __init__(self, split="train", transform=None):
        self.split = split
        self.transform = transform
        self.image_paths = []
        self.labels = []
        
        split_dir = DATA_DIR / split
        for cls_name in CLASSES:
            cls_folder = split_dir / cls_name
            if not cls_folder.exists():
                continue
            for img_p in cls_folder.glob("*.jpg"):
                self.image_paths.append(img_p)
                self.labels.append(CLASS_TO_IDX[cls_name])
                
    def __len__(self):
        return len(self.image_paths)
        
    def __getitem__(self, idx):
        img_path = str(self.image_paths[idx])
        label = self.labels[idx]
        
        # Görüntüyü oku (Grayscale)
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"Görüntü okunamadı: {img_path}")
            
        # Önceden eğitilmiş modeller (ResNet vb.) 3 kanal RGB bekler
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented["image"]
            
        return image, torch.tensor(label, dtype=torch.long)
