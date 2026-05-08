import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms, models
from PIL import Image
import re

# ==============================================================================
# 1. Data Transformations
# ==============================================================================

def get_transforms():
    """
    Eğitim ve doğrulama/test setleri için veri dönüşümlerini sağlar.
    - Görüntüleri 128x128 boyutuna getirir.
    - Eğitim için Data Augmentation (Rastgele Döndürme, Yatay Çevirme, Parlaklık değişimi) uygular.
    - ImageNet standartlarına göre normalize eder.
    """
    # ImageNet ortalama ve standart sapma değerleri
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.RandomRotation(degrees=15),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])

    val_test_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])

    return train_transform, val_test_transform

# ==============================================================================
# 2. Custom Dataset (Validation)
# ==============================================================================

class RPSValidationDataset(Dataset):
    """
    Validation klasörü altında alt klasörler olmadan doğrudan bulunan
    resimlerin (örn: paper-hires1.png, rock1.png) etiketlerini
    dosya isminden okuyan özel Dataset sınıfı.
    """
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        
        # Sadece dosya olanları alıyoruz
        self.image_files = []
        if os.path.exists(root_dir):
            self.image_files = [f for f in os.listdir(root_dir) if os.path.isfile(os.path.join(root_dir, f))]
            
        # ImageFolder alfabetik olarak ['paper', 'rock', 'scissors'] eşlemesi yapar
        # Buna uygun olarak biz de class_to_idx oluşturuyoruz
        self.class_to_idx = {'paper': 0, 'rock': 1, 'scissors': 2}

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.root_dir, img_name)
        
        # Resmi yükle
        image = Image.open(img_path).convert("RGB")
        
        # Etiket ayrıştırma (String split ve regex ile)
        # Örnek: "paper-hires1.png" -> split('-')[0] -> "paper"
        # Örnek: "rock1.png" -> sayıyı regex ile veya string manipulation ile ayır -> "rock"
        
        lower_name = img_name.lower()
        
        # Yöntem 1: Eğer doğrudan '-' varsa ona göre böl
        if '-' in lower_name:
            label_str = lower_name.split('-')[0]
        else:
            # Yöntem 2: Eğer '-' yoksa (örn: rock1.png), rakamlara göre bölelim
            label_str = re.split(r'\d', lower_name)[0]
            
        # Garanti olması açısından baştaki/sondaki boşlukları ve uzantıyı vs. temizleyelim
        label_str = label_str.split('.')[0].strip()
        
        # Etiketi index değerine çevir
        label = self.class_to_idx.get(label_str, -1)
        
        if self.transform:
            image = self.transform(image)
            
        return image, label

# ==============================================================================
# 3. DataLoaders
# ==============================================================================

def get_dataloaders(data_dir, batch_size=32):
    """
    Train ve Test klasörlerini ImageFolder ile,
    Validation klasörünü özel Dataset sınıfı ile yükler.
    """
    train_transform, val_test_transform = get_transforms()
    
    train_dir = os.path.join(data_dir, 'train')
    test_dir = os.path.join(data_dir, 'test')
    val_dir = os.path.join(data_dir, 'validation')
    
    # 1. Eğitim Seti (ImageFolder)
    train_dataset = datasets.ImageFolder(root=train_dir, transform=train_transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=False)
    
    # 2. Test Seti (ImageFolder)
    test_dataset = datasets.ImageFolder(root=test_dir, transform=val_test_transform)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)
    
    # 3. Validation Seti (Custom Dataset)
    val_loader = None
    if os.path.exists(val_dir):
        val_dataset = RPSValidationDataset(root_dir=val_dir, transform=val_test_transform)
        if len(val_dataset) > 0:
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)
    
    class_names = train_dataset.classes
    return train_loader, val_loader, test_loader, class_names

# ==============================================================================
# 4. Derin Öğrenme Modelleri (3 Sınıf için)
# ==============================================================================

class CustomCNN(nn.Module):
    """Özel ve basit bir Evrişimli Sinir Ağı (CNN)"""
    def __init__(self, num_classes=3):
        super(CustomCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16 * 16, 512), # 128x128 boyut -> 3 kez MaxPool2d -> 16x16
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

def get_vgg16(num_classes=3):
    """Son sınıflandırma katmanı 3 sınıfa göre değiştirilmiş VGG16"""
    model = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
    num_ftrs = model.classifier[6].in_features
    model.classifier[6] = nn.Linear(num_ftrs, num_classes)
    return model

def get_resnet50(num_classes=3):
    """Son tam bağlı (fc) katmanı 3 sınıfa göre değiştirilmiş ResNet50"""
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    return model

def get_mobilenet_v2(num_classes=3):
    """Son sınıflandırma katmanı 3 sınıfa göre değiştirilmiş MobileNet_V2"""
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, num_classes)
    return model

def get_efficientnet_b0(num_classes=3):
    """Son sınıflandırma katmanı 3 sınıfa göre değiştirilmiş EfficientNet_B0"""
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, num_classes)
    return model

# ==============================================================================
# 5. Parametre Hesaplama ve Test
# ==============================================================================

def print_model_parameters(model, model_name="Model"):
    """Bir modelin toplam parametre sayisini hesaplar ve ekrana yazdirir."""
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[{model_name}] Toplam Parametre Sayisi: {total_params:,}")

def test_pipeline():
    """Modelleri ve DataLoader yapılarını test etmek için fonksiyon"""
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
    data_dir = r"c:\Users\oguz_\OneDrive\Masaüstü\derin rps\Rock-Paper-Scissors"
    if os.path.exists(data_dir):
        print(f"\nVeri seti yukleniyor... ({data_dir})")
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
        print(f"\nUYARI: Veri seti yolu bulunamadi: {data_dir}")

if __name__ == "__main__":
    test_pipeline()
