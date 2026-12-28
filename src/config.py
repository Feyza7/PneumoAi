from pathlib import Path
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "reports" / "week2_augmentations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "normal",
    "pneumonia_bacterial",
    "pneumonia_viral",
    "covid19",
    "tuberculosis"
]
NUM_CLASSES = len(CLASSES)
CLASS_TO_IDX = {cls_name: i for i, cls_name in enumerate(CLASSES)}
IDX_TO_CLASS = {i: cls_name for i, cls_name in enumerate(CLASSES)}

# Model Giriş Parametreleri
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
NUM_WORKERS = 2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"