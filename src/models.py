"""Model definitions: base CNN (trained from scratch) and DenseNet201 (transfer learning)."""
import torch
import torch.nn as nn
from torchvision import models

from .config import DEVICE, NUM_CLASSES, IMG_SIZE


# TODO: BaseCNN(nn.Module)
class BaseCNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, img_size=IMG_SIZE, in_channels=3, dropout=0.25):
        super().__init__()
        channels = [in_channels, 16, 36, 64, 128]
        blocks = []
        for c_in, c_out in zip(channels[:-1], channels[1:]):
            blocks += [
                nn.Conv2d(c_in, c_out, kernel_size=3),   # no padding, as in the paper (Keras "valid")
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2),
            ]
        self.features = nn.Sequential(*blocks)
        self.dropout = nn.Dropout(dropout)


        with torch.no_grad():
            flat_dim = self.features(torch.zeros(1, in_channels, img_size, img_size)).numel()

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, 256), nn.ReLU(inplace=True),   # Dense-1
            nn.Linear(256, 128), nn.ReLU(inplace=True),        # Dense-2
            nn.Linear(128, num_classes),                        # output layer
        )

    def forward(self, x):
        x = self.features(x)
        x = self.dropout(x)
        return self.classifier(x)


# we can build DenseNet quite easily by loading the pre-trained weights from torchvision
def build_densenet201(num_classes=NUM_CLASSES):
    weights = models.DenseNet201_Weights.IMAGENET1K_V1
    model = models.densenet201(weights=weights)

    # freeze convolutional backbone
    for p in model.features.parameters():
        p.requires_grad = False

    model.classifier = nn.Linear(model.classifier.in_features, num_classes)  # 1920 -> num_classes (7 multi-class, 2 binary), new classifier head

    return model.to(DEVICE)


