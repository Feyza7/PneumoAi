import torch
import numpy as np
from collections import Counter
from torch.utils.data import WeightedRandomSampler

def calculate_class_weights(dataset):
    """
    Kayıp fonksiyonu (Loss Function) için ters frekans ağırlıklarını hesaplar.
    Azınlık sınıfların hataları modele daha fazla ceza uygular.
    """
    labels = dataset.labels
    class_counts = Counter(labels)
    total_samples = len(labels)
    num_classes = len(class_counts)
    
    weights = [total_samples / (num_classes * class_counts[i]) for i in range(num_classes)]
    return torch.tensor(weights, dtype=torch.float)

def get_weighted_sampler(dataset):
    """
    DataLoader'ın azınlık sınıflardan (örn. TB) daha sık örnek çekmesini sağlayan sampler.
    """
    labels = dataset.labels
    class_counts = Counter(labels)
    
    class_weights = {cls_idx: 1.0 / count for cls_idx, count in class_counts.items()}
    sample_weights = [class_weights[lbl] for lbl in labels]
    
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    return sampler