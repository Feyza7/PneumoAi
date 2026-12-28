# src/trainer.py

import time
from pathlib import Path
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, accuracy_score

class Trainer:
    def __init__(self, model, train_loader, val_loader, criterion, optimizer, scheduler, device, model_name, save_dir):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.model_name = model_name
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        self.history = {
            "train_loss": [], "val_loss": [],
            "train_acc": [], "val_acc": [],
            "val_f1": []
        }
        self.best_val_f1 = 0.0

    def train_epoch(self):
        self.model.train()
        running_loss = 0.0
        all_preds = []
        all_labels = []

        for images, labels in self.train_loader:
            images = images.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        epoch_loss = running_loss / len(self.train_loader.dataset)
        epoch_acc = accuracy_score(all_labels, all_preds)
        return epoch_loss, epoch_acc

    def validate(self):
        self.model.eval()
        running_loss = 0.0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for images, labels in self.val_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

                running_loss += loss.item() * images.size(0)
                preds = torch.argmax(outputs, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        epoch_loss = running_loss / len(self.val_loader.dataset)
        epoch_acc = accuracy_score(all_labels, all_preds)
        epoch_f1 = f1_score(all_labels, all_preds, average="macro")
        return epoch_loss, epoch_acc, epoch_f1

    def train(self, num_epochs=10, patience=3):
        print(f"\n🚀 {self.model_name.upper()} Eğitimi Başlatıldı ({num_epochs} Epoch)")
        print(f"   Cihaz: {self.device}")
        print("-" * 65)

        early_stop_counter = 0

        for epoch in range(1, num_epochs + 1):
            start_time = time.time()

            train_loss, train_acc = self.train_epoch()
            val_loss, val_acc, val_f1 = self.validate()

            if self.scheduler:
                self.scheduler.step(val_loss)

            elapsed = time.time() - start_time

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_acc"].append(val_acc)
            self.history["val_f1"].append(val_f1)

            print(f"Epoch {epoch:02d}/{num_epochs:02d} [{elapsed:.1f}s] | "
                  f"Train Loss: {train_loss:.4f} Acc: %{train_acc*100:.2f} | "
                  f"Val Loss: {val_loss:.4f} Acc: %{val_acc*100:.2f} F1: %{val_f1*100:.2f}")

            # En iyi modeli kaydet (Macro F1'e göre)
            if val_f1 > self.best_val_f1:
                self.best_val_f1 = val_f1
                save_path = self.save_dir / f"best_{self.model_name}.pth"
                torch.save(self.model.state_dict(), save_path)
                print(f"   ⭐ Yeni en iyi model kaydedildi! (Val F1: %{val_f1*100:.2f}) -> {save_path.name}")
                early_stop_counter = 0
            else:
                early_stop_counter += 1
                if early_stop_counter >= patience:
                    print(f"\n⏹️ Erken durdurma (Early Stopping) tetiklendi! ({patience} epoch gelişme olmadı)")
                    break

        print(f"\n✅ Eğitim Tamamlandı. En iyi Doğrulama F1-Skoru: %{self.best_val_f1*100:.2f}")
        return self.history

    def plot_history(self, save_path):
        """Eğitim ve doğrulama eğrilerini çizer."""
        epochs = range(1, len(self.history["train_loss"]) + 1)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Kayıp Grafiği
        axes[0].plot(epochs, self.history["train_loss"], "b-o", label="Train Loss")
        axes[0].plot(epochs, self.history["val_loss"], "r-s", label="Val Loss")
        axes[0].set_title(f"{self.model_name} - Kayıp (Loss)")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Kayıp")
        axes[0].legend()
        axes[0].grid(True)

        # Doğruluk & F1 Grafiği
        axes[1].plot(epochs, self.history["val_acc"], "g-o", label="Val Accuracy")
        axes[1].plot(epochs, self.history["val_f1"], "m-^", label="Val Macro F1")
        axes[1].set_title(f"{self.model_name} - Başarım Metrikleri")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Skor")
        axes[1].legend()
        axes[1].grid(True)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"📊 Eğitim grafiği kaydedildi: {save_path}")