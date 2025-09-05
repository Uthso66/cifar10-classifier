import torch
import torch.nn as nn
import torch.nn.functional as F
from src.config import Config
import torchvision.models as models

# --------------------- Simple CNN -----------------------

class SimpleCNN(nn.Module):
    def __init__(self, num_classes=Config.num_classes):
        super(SimpleCNN, self).__init__()

        # Convolutional layers
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        
        self.pool = nn.MaxPool2d(2, 2)  # Reduces spatial dimensions by half

        # Calculate correct linear input size
        # After 3 conv layers and 2 pooling layers: 32x32 -> 16x16 -> 8x8
        self.linear_input_size = 128 * 8 * 8  # 128 channels * 8 height * 8 width

        # Fully connected layers
        self.fc1 = nn.Linear(self.linear_input_size, 256)
        self.fc2 = nn.Linear(256, num_classes)

        # Dropout
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))  # 32x32 -> 16x16
        x = self.pool(F.relu(self.conv2(x)))  # 16x16 -> 8x8
        x = F.relu(self.conv3(x))             # Maintains 8x8 spatial dimensions

        x = x.view(-1, self.linear_input_size)  # Flatten correctly
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# --------------------- VGG-like CNN -----------------

class VGGSmall(nn.Module):
    def __init__(self, num_classes=Config.num_classes):
        super(VGGSmall, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.liner_input_size = 256 * 4 * 4
        self.classifier = nn.Sequential(
            nn.Linear(self.liner_input_size, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )
        
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)

        return x;

def ResNet18_Pretrained(num_classes=Config.num_classes):
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    
    # Freeze all layers initially (optional)
    for param in model.parameters():
        param.requires_grad = False
        
    # Replace the final fully connected layer
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    
    return model

def get_model(name="simplecnn", num_classes=Config.num_classes):
    if name.lower() == "simplecnn":
        return SimpleCNN(num_classes=num_classes)
    elif name.lower() == "vggsmall":
        return VGGSmall(num_classes=num_classes)
    elif name == "resnet18_pretrained":
        return ResNet18_Pretrained(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model name: {name}")
