import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
from tqdm import tqdm
import config  

class CustomConvNeXt(nn.Module):
    def __init__(self, num_classes):
        super(CustomConvNeXt, self).__init__()
        weights = ConvNeXt_Tiny_Weights.DEFAULT
        self.model = convnext_tiny(weights=weights)
        self.model.classifier[2] = nn.Linear(self.model.classifier[2].in_features, num_classes)

    def forward(self, x):
        return self.model(x)

dataset = datasets.ImageFolder(root=config.data_dir, transform=config.transform)

train_size = int(config.train_ratio * len(dataset))
val_size = int(config.val_ratio * len(dataset))
test_size = len(dataset) - train_size - val_size
train_dataset, val_dataset, test_dataset = random_split(dataset, [train_size, val_size, test_size])

train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=4)

model = CustomConvNeXt(num_classes=len(dataset.classes))
model = model.to(config.device)

criterion = config.criterion
optimizer = config.optimizer(model)

def train_model(model, dataloader, criterion, optimizer, device, epoch):
    model.train()
    total_loss = 0.0
    for images, labels in tqdm(dataloader, desc=f'Training Epoch {epoch}'):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)

    average_loss = total_loss / len(dataloader.dataset)

    print(f'Epoch {epoch} Training Loss: {average_loss:.4f}')

    with open('train_loss.txt', 'a') as f:
        f.write(f'Epoch {epoch} Training Loss: {average_loss:.4f}\n')

    return average_loss

if __name__ == "__main__":
    min_loss = None
    for epoch in range(config.num_epochs):  
        print(f'Epoch {epoch + 1}/{config.num_epochs}')
        train_loss = train_model(model, train_loader, criterion, optimizer, config.device, epoch)
        if min_loss is None or train_loss < min_loss:
            min_loss = train_loss
            model_path = f"/home/ubuntu/Desktop/staj/ConvNeXT/models/model_epoch_{epoch}.pth"
            torch.save(model.state_dict(), model_path)
            model_path = f"/home/ubuntu/Desktop/staj/ConvNeXT/models/model_epoch_{epoch}.pth"
            torch.save(model.state_dict(), model_path)
