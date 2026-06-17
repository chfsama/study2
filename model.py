"""
Brain Tumor Classification Models
CNN architectures for BRISC 2025 dataset
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class BrainTumorCNN(nn.Module):
    """
    Custom CNN architecture for brain tumor classification.
    Designed specifically for MRI image classification with 4 classes.
    """

    def __init__(self, num_classes=4, dropout_rate=0.5):
        super(BrainTumorCNN, self).__init__()

        # Feature extraction layers
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 4
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # Classifier layers
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 14 * 14, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(512, num_classes),
        )

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize convolution and batch norm layers."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


class ResNetClassifier(nn.Module):
    """
    Transfer learning using pre-trained ResNet18.
    Fine-tuned for brain tumor classification.
    """

    def __init__(self, num_classes=4, pretrained=True):
        super(ResNetClassifier, self).__init__()

        # Load pre-trained ResNet18
        self.model = models.resnet18(weights='IMAGENET1K_V1' if pretrained else None)

        # Freeze early layers (optional - can be unfrozen during fine-tuning)
        for param in list(self.model.parameters())[:-20]:
            param.requires_grad = False

        # Replace final layer for our 4-class problem
        num_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.model(x)


class EfficientNetClassifier(nn.Module):
    """
    Transfer learning using pre-trained EfficientNet-B0.
    Lightweight and efficient for medical imaging.
    """

    def __init__(self, num_classes=4, pretrained=True):
        super(EfficientNetClassifier, self).__init__()

        # Load pre-trained EfficientNet-B0
        self.model = models.efficientnet_b0(
            weights='IMAGENET1K_V1' if pretrained else None
        )

        # Replace classifier head
        num_features = self.model.classifier[1].in_features
        self.model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(num_features, num_classes)
        )

    def forward(self, x):
        return self.model(x)


def create_model(model_name='custom_cnn', num_classes=4, pretrained=True):
    """
    Factory function to create different model architectures.

    Args:
        model_name: 'custom_cnn', 'resnet18', or 'efficientnet_b0'
        num_classes: Number of output classes
        pretrained: Whether to use pre-trained weights (for transfer learning models)

    Returns:
        PyTorch model
    """
    models_dict = {
        'custom_cnn': lambda: BrainTumorCNN(num_classes=num_classes),
        'resnet18': lambda: ResNetClassifier(num_classes=num_classes, pretrained=pretrained),
        'efficientnet_b0': lambda: EfficientNetClassifier(num_classes=num_classes, pretrained=pretrained),
    }

    if model_name not in models_dict:
        raise ValueError(f"Unknown model: {model_name}. Choose from {list(models_dict.keys())}")

    return models_dict[model_name]()


if __name__ == '__main__':
    # Test model creation
    print("Testing model architectures...\n")

    # Test custom CNN
    print("1. Custom CNN:")
    model = create_model('custom_cnn')
    x = torch.randn(2, 3, 224, 224)
    y = model(x)
    print(f"   Input shape: {x.shape}")
    print(f"   Output shape: {y.shape}")
    print(f"   Parameters: {sum(p.numel() for p in model.parameters()):,}\n")

    # Test ResNet18
    print("2. ResNet18:")
    model = create_model('resnet18')
    y = model(x)
    print(f"   Input shape: {x.shape}")
    print(f"   Output shape: {y.shape}")
    print(f"   Parameters: {sum(p.numel() for p in model.parameters()):,}\n")

    # Test EfficientNet-B0
    print("3. EfficientNet-B0:")
    model = create_model('efficientnet_b0')
    y = model(x)
    print(f"   Input shape: {x.shape}")
    print(f"   Output shape: {y.shape}")
    print(f"   Parameters: {sum(p.numel() for p in model.parameters()):,}")
