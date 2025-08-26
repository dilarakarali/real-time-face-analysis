
#GEREK YOK BUNA TESTİN İÇİNE EKLEDİK

import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader,random_split
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
from tqdm import tqdm
import config

# Custom model class
class CustomConvNeXt(nn.Module):
    def __init__(self, num_classes):
        super(CustomConvNeXt, self).__init__()
        weights = ConvNeXt_Tiny_Weights.DEFAULT
        self.model = convnext_tiny(weights=weights)
        self.model.classifier[2] = nn.Linear(self.model.classifier[2].in_features, num_classes)

    def forward(self, x):
        return self.model(x)

# Tüm veri kümesini yükleyelim
dataset = datasets.ImageFolder(root=config.data_dir, transform=config.transform)

# Veri setini %80 train, %10 validation, %10 test olarak bölme
train_size = int(config.train_ratio * len(dataset))
val_size = int(config.val_ratio * len(dataset))
test_size = len(dataset) - train_size - val_size
train_dataset, val_dataset, test_dataset = random_split(dataset, [train_size, val_size, test_size])

# Validation verisi DataLoader
val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=4)

# Custom modelini oluşturma ve yükleme
model = CustomConvNeXt(num_classes=len(dataset.classes))
model.load_state_dict(torch.load(config.model_path))  # Model yolunu buradan alıyoruz
model = model.to(config.device)
model.eval()

# Validation fonksiyonu
def validate_model(model, dataloader, device):
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc='Validation'):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f'Validation Accuracy: {accuracy:.2f}%')

if __name__ == "__main__":
    validate_model(model, val_loader, config.device)
