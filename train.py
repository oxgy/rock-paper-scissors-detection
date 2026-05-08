import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import datasets, models

# dataset.py'den gerekli fonksiyon ve modellerin ice aktarilmasi
from dataset import (
    get_dataloaders, get_transforms, RPSValidationDataset,
    CustomCNN, get_vgg16, get_mobilenet_v2
)

# ==============================================================================
# Ortak Egitim Fonksiyonu
# ==============================================================================

def train_model(model, train_loader, val_loader, epochs, optimizer, criterion, device):
    """Modeli eğitir ve her epoch için loss/accuracy geçmişini döndürür."""
    model.to(device)
    
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': []
    }
    
    for epoch in range(epochs):
        # --- Training Phase ---
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            correct_train += torch.sum(preds == labels.data).item()
            total_train += labels.size(0)
            
        epoch_train_loss = running_loss / total_train
        epoch_train_acc = correct_train / total_train
        
        history['train_loss'].append(epoch_train_loss)
        history['train_acc'].append(epoch_train_acc)
        
        # --- Validation Phase ---
        model.eval()
        running_val_loss = 0.0
        correct_val = 0
        total_val = 0
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                running_val_loss += loss.item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                correct_val += torch.sum(preds == labels.data).item()
                total_val += labels.size(0)
                
        epoch_val_loss = running_val_loss / total_val
        epoch_val_acc = correct_val / total_val
        
        history['val_loss'].append(epoch_val_loss)
        history['val_acc'].append(epoch_val_acc)
        
        print(f"Epoch {epoch+1}/{epochs} | "
              f"Train Loss: {epoch_train_loss:.4f} Acc: {epoch_train_acc:.4f} | "
              f"Val Loss: {epoch_val_loss:.4f} Acc: {epoch_val_acc:.4f}")
              
    return history

# ==============================================================================
# Yardimci Dataloader (Senaryo 1 Icin)
# ==============================================================================

def get_dataloaders_no_aug(data_dir, batch_size=32):
    """Sadece Resize ve ToTensor uygular (Augmentation olmadan)"""
    _, val_test_transform = get_transforms()
    
    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'validation')
    
    train_dataset = datasets.ImageFolder(root=train_dir, transform=val_test_transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=False)
    
    val_dataset = RPSValidationDataset(root_dir=val_dir, transform=val_test_transform)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)
    
    return train_loader, val_loader

# ==============================================================================
# Senaryolar
# ==============================================================================

def scenario_1_overfitting(data_dir, device, epochs=5):
    print("\n--- Senaryo 1: Overfitting ve Çözümü ---")
    
    # Veri yükleme (Augmentation OLMADAN)
    train_loader_no_aug, val_loader_no_aug = get_dataloaders_no_aug(data_dir, batch_size=32)
    criterion = nn.CrossEntropyLoss()
    
    # Asama A: Normal VGG16 (Overfitting beklenen)
    print("\nAşama A: VGG16 Augmentation Olmadan (Overfitting)")
    model_overfit = get_vgg16(num_classes=3)
    # L2 olmadan
    optimizer_overfit = optim.Adam(model_overfit.parameters(), lr=1e-4)
    hist_overfit = train_model(model_overfit, train_loader_no_aug, val_loader_no_aug, epochs, optimizer_overfit, criterion, device)
    
    torch.cuda.empty_cache()
    
    # Asama B: L2 Regularization ile cözüm
    print("\nAşama B: VGG16 L2 Regularization (weight_decay) ile")
    model_l2 = get_vgg16(num_classes=3)
    # weight_decay eklendi
    optimizer_l2 = optim.Adam(model_l2.parameters(), lr=1e-4, weight_decay=1e-2)
    hist_l2 = train_model(model_l2, train_loader_no_aug, val_loader_no_aug, epochs, optimizer_l2, criterion, device)
    
    # Grafik Cizimi
    epochs_range = range(1, epochs + 1)
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, hist_overfit['train_loss'], label='Overfit Train Loss', color='red', linestyle='--')
    plt.plot(epochs_range, hist_overfit['val_loss'], label='Overfit Val Loss', color='red')
    plt.plot(epochs_range, hist_l2['train_loss'], label='L2 Train Loss', color='blue', linestyle='--')
    plt.plot(epochs_range, hist_l2['val_loss'], label='L2 Val Loss', color='blue')
    plt.title('Loss: Overfitting vs L2 Regularization')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, hist_overfit['train_acc'], label='Overfit Train Acc', color='red', linestyle='--')
    plt.plot(epochs_range, hist_overfit['val_acc'], label='Overfit Val Acc', color='red')
    plt.plot(epochs_range, hist_l2['train_acc'], label='L2 Train Acc', color='blue', linestyle='--')
    plt.plot(epochs_range, hist_l2['val_acc'], label='L2 Val Acc', color='blue')
    plt.title('Accuracy: Overfitting vs L2 Regularization')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('scenario_1_overfitting.png')
    print("Grafik kaydedildi: scenario_1_overfitting.png")

def scenario_2_learning_rate(data_dir, device, epochs=5):
    print("\n--- Senaryo 2: Öğrenme Hızı (Learning Rate) ---")
    
    train_loader, val_loader, _, _ = get_dataloaders(data_dir, batch_size=32)
    criterion = nn.CrossEntropyLoss()
    
    lrs = [0.1, 0.001, 0.0001]
    histories = {}
    
    for lr in lrs:
        print(f"\nEğitim Başlıyor: LR = {lr}")
        model = CustomCNN(num_classes=3)
        optimizer = optim.Adam(model.parameters(), lr=lr)
        hist = train_model(model, train_loader, val_loader, epochs, optimizer, criterion, device)
        histories[lr] = hist['train_loss']
        torch.cuda.empty_cache()
        
    # Grafik Cizimi
    epochs_range = range(1, epochs + 1)
    plt.figure(figsize=(8, 6))
    
    for lr, losses in histories.items():
        plt.plot(epochs_range, losses, label=f'LR = {lr}', marker='o')
        
    plt.title('Farklı Learning Rate Değerlerinde Training Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Training Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('scenario_2_learning_rate.png')
    print("Grafik kaydedildi: scenario_2_learning_rate.png")

def get_mobilenet_v2_scratch(num_classes=3):
    """Ağırlıklar olmadan (scratch) MobileNet_V2 oluşturur."""
    model = models.mobilenet_v2(weights=None)
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, num_classes)
    return model

def scenario_3_transfer_learning(data_dir, device, epochs=5):
    print("\n--- Senaryo 3: Transfer Learning (Fine-Tuning vs Scratch) ---")
    
    train_loader, val_loader, _, _ = get_dataloaders(data_dir, batch_size=32)
    criterion = nn.CrossEntropyLoss()
    
    # Asama A: Fine-Tuning (ImageNet ağırlıkları ile)
    print("\nAşama A: MobileNet_V2 Fine-Tuning (ImageNet Ağırlıkları)")
    model_ft = get_mobilenet_v2(num_classes=3)
    optimizer_ft = optim.Adam(model_ft.parameters(), lr=1e-4)
    hist_ft = train_model(model_ft, train_loader, val_loader, epochs, optimizer_ft, criterion, device)
    
    torch.cuda.empty_cache()
    
    # Asama B: From Scratch (Ağırlıksız)
    print("\nAşama B: MobileNet_V2 From Scratch (Rastgele Ağırlıklar)")
    model_scratch = get_mobilenet_v2_scratch(num_classes=3)
    optimizer_scratch = optim.Adam(model_scratch.parameters(), lr=1e-4)
    hist_scratch = train_model(model_scratch, train_loader, val_loader, epochs, optimizer_scratch, criterion, device)
    
    # Grafik Cizimi
    epochs_range = range(1, epochs + 1)
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, hist_ft['val_loss'], label='Fine-Tuning Val Loss', color='green', marker='o')
    plt.plot(epochs_range, hist_scratch['val_loss'], label='Scratch Val Loss', color='orange', marker='x')
    plt.title('Validation Loss: Fine-Tuning vs Scratch')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, hist_ft['val_acc'], label='Fine-Tuning Val Acc', color='green', marker='o')
    plt.plot(epochs_range, hist_scratch['val_acc'], label='Scratch Val Acc', color='orange', marker='x')
    plt.title('Validation Accuracy: Fine-Tuning vs Scratch')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('scenario_3_transfer_learning.png')
    print("Grafik kaydedildi: scenario_3_transfer_learning.png")

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Kullanilan cihaz: {device}")
    
    data_dir = r"c:\Users\oguz_\OneDrive\Masaüstü\derin rps\Rock-Paper-Scissors"
    
    # Istenilen epoch sayisi: 5
    EPOCHS = 5
    
    if os.path.exists(data_dir):
        total_start = time.time()
        
        s1_start = time.time()
        scenario_1_overfitting(data_dir, device, epochs=EPOCHS)
        s1_time = time.time() - s1_start
        print(f"-> Senaryo 1 süresi: {s1_time:.2f} saniye")
        
        s2_start = time.time()
        scenario_2_learning_rate(data_dir, device, epochs=EPOCHS)
        s2_time = time.time() - s2_start
        print(f"-> Senaryo 2 süresi: {s2_time:.2f} saniye")
        
        s3_start = time.time()
        scenario_3_transfer_learning(data_dir, device, epochs=EPOCHS)
        s3_time = time.time() - s3_start
        print(f"-> Senaryo 3 süresi: {s3_time:.2f} saniye")
        
        total_time = time.time() - total_start
        print(f"\nTüm senaryolar tamamlandı ve grafikler kaydedildi. Toplam Eğitim Süresi: {total_time:.2f} saniye ({total_time/60:.2f} dakika)")
    else:
        print(f"HATA: Veri seti bulunamadi ({data_dir}). Lutfen veri setini dogru yola koyun.")
