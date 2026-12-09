"""Model definitions: base CNN (trained from scratch) and DenseNet201 (transfer learning)."""
import torch.nn as nn
from torchvision import models

from .config import DEVICE, NUM_CLASSES


# TODO: BaseCNN(nn.Module)


# we can build DenseNet quite easily by loading the pre-trained weights from torchvision
def build_densenet201():
    weights = models.DenseNet201_Weights.IMAGENET1K_V1
    model = models.densenet201(weights=weights)

    # freeze convolutional backbone
    for p in model.features.parameters():
        p.requires_grad = False

    model.classifier = nn.Linear(model.classifier.in_features, NUM_CLASSES)  # 1920 -> 7, defines new classifier head

    return model.to(DEVICE)
