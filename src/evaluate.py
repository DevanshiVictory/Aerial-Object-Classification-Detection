import torch
from torchvision import models
from sklearn.metrics import classification_report, confusion_matrix
from data_utils import get_dataloaders

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def evaluate_model(model_path="models/classifier.pth"):

    _, _, test_loader, classes = get_dataloaders("data/classification_dataset")

    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    y_true = []
    y_pred = []

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=classes))

if __name__ == "__main__":
    evaluate_model()
