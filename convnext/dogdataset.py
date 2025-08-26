import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import cv2
from PIL import Image

# Eğitim ve Test Ayarları
batch_size = 32
num_epochs = 10
learning_rate = 1e-4

# Veri transformasyonları
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Veri kümesi yolu
data_dir = '/home/ubuntu/Desktop/staj/ConvNeXT'

# Eğitim ve test veri kümesi
train_dataset = datasets.ImageFolder(root=f'{data_dir}/train', transform=transform)
test_dataset = datasets.ImageFolder(root=f'{data_dir}/test', transform=transform)

# DataLoader oluşturma
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

# Cihaz ayarları
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ConvNeXT Tiny modelini yükleme
weights = ConvNeXt_Tiny_Weights.DEFAULT
model = convnext_tiny(weights=weights)


# Son katmanı yeniden tanımlama
model.classifier[2] = nn.Linear(model.classifier[2].in_features, len(train_dataset.classes))
model = model.to(device)

# Kayıp fonksiyonu ve optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# Eğitim fonksiyonu
def train_model(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    for images, labels in tqdm(dataloader, desc='Training'):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)

    average_loss = total_loss / len(dataloader.dataset)
    print(f'Training Loss: {average_loss:.4f}')
    return average_loss

# Test fonksiyonu
def evaluate_model(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct_predictions = 0
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc='Testing'):
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)
            
            _, predicted = torch.max(outputs, 1)
            correct_predictions += torch.sum(predicted == labels.data).item()
            total_loss += loss.item() * images.size(0)

    average_loss = total_loss / len(dataloader.dataset)
    accuracy = (correct_predictions / len(dataloader.dataset)) * 100
    print(f'Test Loss: {average_loss:.4f}')
    print(f'Test Accuracy: {accuracy:.2f}%')
    return average_loss, accuracy

# Eğitim döngüsü
for epoch in range(num_epochs):
    print(f'Epoch {epoch + 1}/{num_epochs}')
    train_loss = train_model(model, train_loader, criterion, optimizer, device)
    test_loss, test_accuracy = evaluate_model(model, test_loader, criterion, device)


def process_video(video_path, model, transform, device):
    model.eval()
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Error opening video file.")
        return

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (1280, 720))
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img)
        img = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(img)
            _, preds = torch.max(outputs, 1)
            predicted_label = train_dataset.classes[preds.item()]

        display_frame = cv2.putText(frame, f'Predicted label: {predicted_label}', (10, 30), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.imshow('Video', display_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    
video_path = '/home/ubuntu/Desktop/staj/ConvNeXT/6588293-sd_360_640_30fps.mp4'
process_video(video_path, model, transform, device)
