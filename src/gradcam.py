# src/gradcam.py

import sys
import argparse
from pathlib import Path

# Windows konsol UTF-8 desteği
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

from src.config import BASE_DIR, DEVICE, CLASSES
from src.augmentations import get_transforms
from src.evaluate import load_trained_model, CLASS_NAMES_TR

class GradCAM:
    """
    Tüm mimariler (CNN, ConvNeXt, Transformer) için evrensel Grad-CAM sınıfı.
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        self.target_layer.register_forward_hook(self._save_activations)
        self.target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, module, input, output):
        self.activations = output

    def _save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate_heatmap(self, input_tensor, target_class=None):
        self.model.eval()
        output = self.model(input_tensor)

        if target_class is None:
            target_class = torch.argmax(output, dim=1).item()

        self.model.zero_grad()
        score = output[0, target_class]
        score.backward()

        # Transformer (3D tensor) vs CNN (4D tensor) uyumluluğu
        if self.gradients.dim() == 4:
            weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
            cam = torch.sum(weights * self.activations, dim=1).squeeze()
        elif self.gradients.dim() == 3:  # ViT gibi modeller için
            weights = torch.mean(self.gradients[:, 1:, :], dim=1, keepdim=True)
            cam = torch.sum(weights * self.activations[:, 1:, :], dim=2).squeeze()
            side = int(np.sqrt(cam.size(0)))
            cam = cam.reshape(side, side)
        else:
            cam = self.activations.squeeze()

        cam = torch.relu(cam)  # Sadece pozitif aktivasyon
        cam = cam.detach().cpu().numpy()
        cam = cv2.resize(cam, (224, 224))
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)  # 0-1 normalize
        prob = torch.softmax(output, dim=1)[0, target_class].item()
        return cam, target_class, prob

def get_target_layer(model, model_name: str):
    """Her model mimarisinin son özellik katmanını otomatik seçer."""
    name = model_name.lower()
    if "densenet" in name:
        return model.features.denseblock4
    elif "convnext" in name:
        return model.features[7]
    elif "resnet" in name:
        return model.layer4[-1]
    elif "efficientnet" in name:
        return model.features[-1]
    elif "vit" in name:
        return model.encoder.layers[-1].ln_1
    else:
        # Genel geriye dönük seçim
        for module in reversed(list(model.modules())):
            if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
                return module
        raise ValueError(f"Hedef katman bulunamadı: {model_name}")

def overlay_heatmap_on_image(orig_img_path: str, heatmap: np.ndarray, alpha: float = 0.5):
    orig = cv2.imread(str(orig_img_path))
    orig = cv2.resize(orig, (224, 224))

    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(orig, 1 - alpha, heatmap_color, alpha, 0)
    return cv2.cvtColor(orig, cv2.COLOR_BGR2RGB), cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

def run_gradcam_summary(model_name="convnext_tiny"):
    print("=" * 70)
    print(f"🔥 GRAD-CAM ODAK HARİTASI ÜRETİLİYOR: {model_name.upper()}")
    print("=" * 70)

    models_dir = BASE_DIR / "models"
    reports_dir = BASE_DIR / "reports" / "week4_evaluation" / "gradcam_samples"
    reports_dir.mkdir(parents=True, exist_ok=True)

    weight_path = models_dir / f"best_{model_name}.pth"
    if not weight_path.exists():
        print(f"❌ {weight_path.name} bulunamadı!")
        return

    model = load_trained_model(model_name, weight_path)
    target_layer = get_target_layer(model, model_name)
    grad_cam = GradCAM(model, target_layer)
    transform = get_transforms(split="val")

    test_dir = BASE_DIR / "data" / "processed" / "test"
    fig, axes = plt.subplots(len(CLASSES), 3, figsize=(11, 3.2 * len(CLASSES)))

    for row, cls_name in enumerate(CLASSES):
        cls_folder = test_dir / cls_name
        sample_imgs = list(cls_folder.glob("*.jpg"))
        if not sample_imgs:
            continue
        sample_img_path = sample_imgs[0]

        img = cv2.imread(str(sample_img_path), cv2.IMREAD_GRAYSCALE)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        tensor = transform(image=img_rgb)["image"].unsqueeze(0).to(DEVICE)

        cam, pred_idx, prob = grad_cam.generate_heatmap(tensor)
        orig_disp, overlay_disp = overlay_heatmap_on_image(sample_img_path, cam)

        true_name = CLASS_NAMES_TR[row]
        pred_name = CLASS_NAMES_TR[pred_idx]

        axes[row, 0].imshow(orig_disp)
        axes[row, 0].set_title(f"Gerçek: {true_name}", fontsize=10, fontweight="bold")
        axes[row, 0].axis("off")

        axes[row, 1].imshow(cam, cmap="jet")
        axes[row, 1].set_title("Aktivasyon Isı Haritası", fontsize=10)
        axes[row, 1].axis("off")

        axes[row, 2].imshow(overlay_disp)
        axes[row, 2].set_title(
            f"Tahmin: {pred_name} (%{prob*100:.1f})", 
            fontsize=10, fontweight="bold", 
            color="darkgreen" if pred_idx == row else "darkred"
        )
        axes[row, 2].axis("off")

    save_path = reports_dir / f"{model_name}_gradcam_summary.png"
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"✅ Görsel başarıyla kaydedildi: {save_path.name}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="convnext_tiny", 
                        choices=["convnext_tiny", "densenet121", "resnet50", "efficientnet_b3", "vit_b_16"])
    args = parser.parse_args()
    run_gradcam_summary(args.model)