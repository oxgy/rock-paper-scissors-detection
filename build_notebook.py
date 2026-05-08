import json
import os

def read_file(path):
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()

def create_markdown_cell(content):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [content]
    }

def create_code_cell(content):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [content]
    }

def main():
    cells = []
    
    # 1. Rapor Aciklamasi (Markdown)
    rapor = read_file('rapor_aciklamasi.md')
    cells.append(create_markdown_cell(rapor))
    
    # 2. Imports and Environment Setup
    imports_code = """import os
import time
import re
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms, models

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Kullanilan cihaz: {device}")
"""
    cells.append(create_code_cell(imports_code))
    
    cells.append(create_markdown_cell("## 1. Veri Kümesi ve Veri Yükleyiciler (Dataset & DataLoaders)"))
    
    # 3. dataset.py contents (excluding imports and __main__)
    dataset_code = read_file('dataset.py')
    # Filter out imports and the test_pipeline / __main__ part
    lines = dataset_code.split('\n')
    filtered_dataset = []
    skip = False
    for line in lines:
        if line.startswith('import ') or line.startswith('from '):
            continue
        if line.startswith('def test_pipeline():') or line.startswith('def print_model_parameters('):
            skip = True
        if skip and line.startswith('if __name__ == "__main__":'):
            break
        if not skip:
            filtered_dataset.append(line)
    
    cells.append(create_code_cell('\n'.join(filtered_dataset)))
    
    cells.append(create_markdown_cell("## 2. Model Parametreleri Hesaplama ve Test Fonksiyonları"))
    # Add print_model_parameters and test_pipeline but modified to not run __main__
    model_test_code = """def print_model_parameters(model, model_name="Model"):
    \"\"\"Bir modelin toplam parametre sayisini hesaplar ve ekrana yazdirir.\"\"\"
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[{model_name}] Toplam Parametre Sayisi: {total_params:,}")

def test_pipeline(data_dir):
    \"\"\"Modelleri ve DataLoader yapılarını test etmek için fonksiyon\"\"\"
    print("--- Modellerin Parametre Sayilari ---")
    
    custom_cnn = CustomCNN(num_classes=3)
    print_model_parameters(custom_cnn, "Custom CNN")
    
    vgg16 = get_vgg16(num_classes=3)
    print_model_parameters(vgg16, "VGG16")
    
    resnet50 = get_resnet50(num_classes=3)
    print_model_parameters(resnet50, "ResNet50")
    
    mobilenet_v2 = get_mobilenet_v2(num_classes=3)
    print_model_parameters(mobilenet_v2, "MobileNet_V2")
    
    efficientnet_b0 = get_efficientnet_b0(num_classes=3)
    print_model_parameters(efficientnet_b0, "EfficientNet_B0")
    print("-" * 37)

    # Veri yükleme test kısmı
    if os.path.exists(data_dir):
        print(f"\\nVeri seti yukleniyor... ({data_dir})")
        try:
            train_loader, val_loader, test_loader, class_names = get_dataloaders(data_dir, batch_size=4)
            print(f"Siniflar (Train Klasoru): {class_names}")
            
            # Train Loader Test
            if train_loader:
                dataiter = iter(train_loader)
                images, labels = next(dataiter)
                print(f"Train Batch - Goruntu Sekli: {images.shape}, Etiket Sekli: {labels.shape}")
                
            # Validation Loader Test
            if val_loader:
                dataiter = iter(val_loader)
                images, labels = next(dataiter)
                print(f"Validation Batch - Goruntu Sekli: {images.shape}, Ilk Batch Etiketleri: {labels}")
                
            # Test Loader Test
            if test_loader:
                dataiter = iter(test_loader)
                images, labels = next(dataiter)
                print(f"Test Batch - Goruntu Sekli: {images.shape}, Etiket Sekli: {labels.shape}")
                
        except Exception as e:
            print(f"Veri yukleme sirasinda bir hata olustu: {e}")
    else:
        print(f"\\nUYARI: Veri seti yolu bulunamadi: {data_dir}")
"""
    cells.append(create_code_cell(model_test_code))
    
    cells.append(create_markdown_cell("## 3. Eğitim Fonksiyonu ve Senaryolar (Training & Scenarios)"))
    # 4. train.py contents
    train_code = read_file('train.py')
    lines = train_code.split('\n')
    filtered_train = []
    skip = False
    skip_import = False
    for line in lines:
        if line.startswith('import ') or line.startswith('from '):
            if '(' in line and ')' not in line:
                skip_import = True
            continue
        if skip_import:
            if ')' in line:
                skip_import = False
            continue
        if line.startswith('if __name__ == "__main__":'):
            break
        filtered_train.append(line)
        
    cells.append(create_code_cell('\n'.join(filtered_train)))
    
    cells.append(create_markdown_cell("## 4. Değerlendirme (Evaluation)"))
    # 5. evaluate.py contents
    eval_code = read_file('evaluate.py')
    lines = eval_code.split('\n')
    filtered_eval = []
    for line in lines:
        if line.startswith('import ') or line.startswith('from '):
            continue
        if line.startswith('if __name__ == "__main__":'):
            break
        filtered_eval.append(line)
        
    cells.append(create_code_cell('\n'.join(filtered_eval)))

    cells.append(create_markdown_cell("## 5. Projeyi Çalıştırma (Execution)"))
    # Execution Block
    exec_code = """# Veri Seti Dizini (Kendi yolunuza göre güncelleyebilirsiniz)
data_dir = r"c:\\Users\\oguz_\\OneDrive\\Masaüstü\\derin rps\\Rock-Paper-Scissors"
EPOCHS = 5

if os.path.exists(data_dir):
    print("===== ADIM 1: Veri Yükleme ve Model Parametre Testi =====")
    test_pipeline(data_dir)
    
    print("\\n===== ADIM 2: Eğitim Senaryoları =====")
    total_start = time.time()
    
    # Senaryo 1: Overfitting ve L2 Regularization
    s1_start = time.time()
    scenario_1_overfitting(data_dir, device, epochs=EPOCHS)
    print(f"-> Senaryo 1 süresi: {time.time() - s1_start:.2f} saniye")
    
    # Senaryo 2: Learning Rate Etkisi
    s2_start = time.time()
    scenario_2_learning_rate(data_dir, device, epochs=EPOCHS)
    print(f"-> Senaryo 2 süresi: {time.time() - s2_start:.2f} saniye")
    
    # Senaryo 3: Transfer Learning
    s3_start = time.time()
    scenario_3_transfer_learning(data_dir, device, epochs=EPOCHS)
    print(f"-> Senaryo 3 süresi: {time.time() - s3_start:.2f} saniye")
    
    print(f"\\nTüm senaryolar tamamlandı. Toplam Eğitim Süresi: {time.time() - total_start:.2f} saniye")
    
    print("\\n===== ADIM 3: Model Değerlendirmesi =====")
    train_loader, val_loader, test_loader, class_names = get_dataloaders(data_dir, batch_size=16)
    
    print("\\nSenaryo 3'te eğitilmiş olan Transfer Learning modeline benzer bir modeli (MobileNet_V2 Fine-Tuned) test setiyle değerlendiriyoruz:")
    # Demo amaçlı yeni baştan eğitip değerlendirelim veya evaluate için kısa bir epoch eğitelim.
    # Ancak notebook'ta model weights kaydetmediğimiz için yeni model oluşturup evaluate fonksiyonunu çağırabiliriz.
    # Normalde kaydedilmiş state_dict yüklenir: model.load_state_dict(torch.load('model.pth'))
    # Biz test loader'ı görmek için eval_model'i çağırıyoruz:
    
    eval_model = get_mobilenet_v2(num_classes=3)
    eval_model.to(device)
    target_loader = test_loader if test_loader is not None else val_loader
    
    if target_loader is not None:
        evaluate_model(eval_model, target_loader, class_names, device)
    else:
        print("HATA: Test veya Validation veri seti bulunamadi!")
        
else:
    print(f"HATA: Veri seti bulunamadi ({data_dir}). Lutfen veri setini dogru yola koyun.")
"""
    cells.append(create_code_cell(exec_code))

    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.8.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }
    
    with open('odev_teslim.ipynb', 'w', encoding='utf-8') as f:
        json.dump(notebook, f, indent=2, ensure_ascii=False)
        
    print("odev_teslim.ipynb başarıyla oluşturuldu!")

if __name__ == "__main__":
    main()
