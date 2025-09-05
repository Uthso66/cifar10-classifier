import os, sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(project_root)

import torch
from src.model import ResNet18_Pretrained
from src.dataset import get_cifar10_loaders
from src.config import Config
from src.utils import set_seed

set_seed(8675903)


def evaluate():
    _, _, test_loader = get_cifar10_loaders(
        batch_size=Config.batch_size,
        num_workers=Config.num_workers
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model= ResNet18_Pretrained(num_classes=Config.num_classes)
    model.load_state_dict(torch.load("experiments/checkpoints/best_model.pth"))
    model = model.to(device)
    model.eval()

    correct, total = 0, 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)

            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    print(f"Test Accuracy: {100.0 * correct / total:.2f}%")


if __name__ == "__main__":
    evaluate()

