import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
from data_utils import get_dataloaders

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def train_model(data_dir="data/classification_dataset", epochs=10):

    train_loader, valid_loader, _, classes = get_dataloaders(data_dir)

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    for epoch in range(epochs):
        model.train()
        running_loss = 0

        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"[Epoch {epoch+1}/{epochs}] Loss: {running_loss:.4f}")

    torch.save(model.state_dict(), "models/classifier.pth")
    print("Model saved to models/classifier.pth")

if __name__ == "__main__":
    train_model()
