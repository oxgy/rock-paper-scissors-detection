import os
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
from dataset import get_dataloaders, get_vgg16

def denormalize_image(tensor):
    """
    ImageNet standartlarina gore normalize edilmis tensoru (C, H, W)
    gorsellestirmek amaciyla tekrar [0, 1] araligina getirir.
    """
    # ImageNet mean and std
    mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)
    
    # Tensorden numpy'a cevir
    img = tensor.cpu().numpy()
    # Denormalize
    img = img * std + mean
    # Gecersiz degerleri [0, 1] arasina kirp
    img = np.clip(img, 0, 1)
    # (C, H, W) -> (H, W, C)
    img = np.transpose(img, (1, 2, 0))
    return img

def evaluate_model(model, data_loader, class_names, device):
    """
    Modeli belirtilen veri seti uzerinde degerlendirir, metrikleri hesaplar ve
    hata analizi gorselleri uretir.
    """
    model.eval()
    
    all_preds = []
    all_labels = []
    
    # Hata analizi icin kullanilacak listeler
    misclassified_images = []
    misclassified_preds = []
    misclassified_trues = []
    
    print("Test seti uzerinde tahminler yapiliyor...\n")
    
    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            # Yanlis tahminleri tespit et
            for i in range(len(preds)):
                if preds[i] != labels[i] and len(misclassified_images) < 6:
                    misclassified_images.append(inputs[i])
                    misclassified_preds.append(preds[i].item())
                    misclassified_trues.append(labels[i].item())
                    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    # ---------------------------------------------------------
    # 1. Sinif Metrikleri (Precision, Recall, F1-Score)
    # ---------------------------------------------------------
    print("-" * 50)
    print("Sınıflandırma Raporu (Classification Report):")
    print("-" * 50)
    print(classification_report(all_labels, all_preds, target_names=class_names, zero_division=0))
    
    # ---------------------------------------------------------
    # 2. Confusion Matrix (Karmasiklik Matrisi)
    # ---------------------------------------------------------
    cm = confusion_matrix(all_labels, all_preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    
    # Gorsellestir ve Kaydet
    plt.figure(figsize=(8, 6))
    disp.plot(cmap=plt.cm.Blues, values_format='d', ax=plt.gca())
    plt.title("Confusion Matrix (Karmasiklik Matrisi)")
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    print("-> Karmaşıklık matrisi 'confusion_matrix.png' olarak kaydedildi.")
    
    # ---------------------------------------------------------
    # 3. Hata Analizi (Yanlis Tahmin Edilen Gorseller)
    # ---------------------------------------------------------
    if len(misclassified_images) > 0:
        num_errors = min(len(misclassified_images), 6)
        # 2 satir, 3 sutun grid
        fig, axes = plt.subplots(2, 3, figsize=(12, 8))
        fig.suptitle("Hata Analizi: Yanlış Tahmin Edilen 6 Görsel", fontsize=16)
        
        for i, ax in enumerate(axes.flat):
            if i < num_errors:
                img = denormalize_image(misclassified_images[i])
                true_label_idx = misclassified_trues[i]
                pred_label_idx = misclassified_preds[i]
                
                true_label_name = class_names[true_label_idx]
                pred_label_name = class_names[pred_label_idx]
                
                ax.imshow(img)
                ax.set_title(f"Gerçek: {true_label_name}\nTahmin: {pred_label_name}", 
                             color="red" if true_label_idx != pred_label_idx else "green")
            ax.axis('off')
            
        plt.tight_layout()
        plt.savefig('error_analysis.png')
        print(f"-> Hata analizi ({num_errors} gorsel) 'error_analysis.png' olarak kaydedildi.")
    else:
        print("-> Hic hata bulunamadi (Modelin dogrulugu %100)! Hata analizi gorseli uretilmedi.")


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Kullanilan cihaz: {device}")
    
    data_dir = r"c:\Users\oguz_\OneDrive\Masaüstü\derin rps\Rock-Paper-Scissors"
    
    if os.path.exists(data_dir):
        # 1. Veri Yukleme
        # Biz test/validation sonuclariyla ilgilendigimiz icin batch_size cok onemli degil
        train_loader, val_loader, test_loader, class_names = get_dataloaders(data_dir, batch_size=16)
        
        # 2. Model Yukleme
        # Odevdeki test mantigini gosterebilmek adina vgg16 modelini kullaniyoruz
        # NORMALDE: model.load_state_dict(torch.load('en_iyi_model.pth')) yapilmali.
        print("\nModel hazirlaniyor (Demo amaciyla egitilmemis/yeni VGG16 yukleniyor)...")
        model = get_vgg16(num_classes=3)
        model = model.to(device)
        
        # 3. Degerlendirme fonksiyonunu cagir
        # Eger test_loader'da veriniz varsa onu, yoksa val_loader'i kullanabilirsiniz.
        target_loader = test_loader if test_loader is not None else val_loader
        
        if target_loader is not None:
            evaluate_model(model, target_loader, class_names, device)
        else:
            print("HATA: Test veya Validation veri seti bulunamadi!")
    else:
        print(f"HATA: Veri seti klasoru bulunamadi: {data_dir}")
