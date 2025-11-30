import torch
from torchvision import datasets, transforms

IMG_SIZE = 224
BATCH_SIZE = 32

def get_dataloaders(data_dir):

    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
    ])

    test_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ])

    train_dataset = datasets.ImageFolder(f"{data_dir}/train", transform=train_transform)
    valid_dataset = datasets.ImageFolder(f"{data_dir}/valid", transform=test_transform)
    test_dataset  = datasets.ImageFolder(f"{data_dir}/test",  transform=test_transform)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    valid_loader = torch.utils.data.DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader  = torch.utils.data.DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    return train_loader, valid_loader, test_loader, train_dataset.classes
