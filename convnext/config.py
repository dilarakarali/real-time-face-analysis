import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms

# Eğitim ayarları
batch_size = 32
num_epochs = 10
learning_rate = 1e-4

# Model yolu ve cihaz ayarları
model_path = '/home/ubuntu/Desktop/staj/ConvNeXT/models/model_epoch_7.pth'  
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Kayıp fonksiyonu
criterion = nn.CrossEntropyLoss()

# Kayıp fonksiyonu ve optimizer
criterion = nn.CrossEntropyLoss()
optimizer = lambda model: optim.Adam(model.parameters(), lr=learning_rate)


# Veri transformasyonları
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Veri kümesi yolu
data_dir = '/home/ubuntu/Desktop/staj/ConvNeXT/train'

# Veri setinin bölünme oranları
train_ratio = 0.8
val_ratio = 0.1
test_ratio = 0.1
