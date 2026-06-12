import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix, classification_report

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import models, transforms

from medmnist import DermaMNIST

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])])

train_dataset = DermaMNIST(split='train',transform=transform,download=True)

val_dataset = DermaMNIST(split='val',transform=transform,download=True)

test_dataset = DermaMNIST(split='test',transform=transform,download=True)

BATCH_SIZE = 64

train_loader = DataLoader(train_dataset,batch_size=BATCH_SIZE,shuffle=True)

val_loader = DataLoader(val_dataset,batch_size=BATCH_SIZE,shuffle=False)

test_loader = DataLoader(test_dataset,batch_size=BATCH_SIZE,shuffle=False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)

model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

for param in model.parameters():
    param.requires_grad = False

model.fc = nn.Linear(model.fc.in_features,7)

model = model.to(device)

LEARNING_RATE = 0.001

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(model.fc.parameters(),lr=LEARNING_RATE)

best_val_acc = 0
EPOCHS = 5

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.squeeze().to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.squeeze().to(device)

            outputs = model(images)

            preds = outputs.argmax(dim=1)

            total += labels.size(0)

            correct += (preds == labels).sum().item()

    val_acc = correct / total

    print(f"Epoch [{epoch+1}/{EPOCHS}] | " f"Loss: {running_loss:.4f} | " f"Val Accuracy: {val_acc:.4f}")

    if val_acc > best_val_acc:

        best_val_acc = val_acc

        torch.save(model.state_dict(),"best_dermamnist_model.pth")

        print("Best model saved.")

model.load_state_dict(torch.load("best_dermamnist_model.pth",map_location=device))

model.eval()

all_preds = []
all_labels = []

correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.squeeze().to(device)

        outputs = model(images)

        preds = outputs.argmax(dim=1)

        total += labels.size(0)

        correct += (preds == labels).sum().item()

        all_preds.extend(preds.cpu().numpy())

        all_labels.extend(labels.cpu().numpy())

test_accuracy = correct / total

print("\n" + "="*50)
print(f"Test Accuracy: {test_accuracy:.4f}")
print("="*50)

print("\nClassification Report:\n")

print(classification_report(all_labels,all_preds,digits=4))

cm = confusion_matrix(all_labels,all_preds)

plt.figure(figsize=(8, 6))
sns.heatmap(cm,annot=True,fmt="d",cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.show()