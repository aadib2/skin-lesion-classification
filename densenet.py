import torch, torch.nn as nn
from torchvision import models
from sklearn.metrics import balanced_accuracy_score, f1_score

NUM_CLASSES = 7
device = "cuda" if torch.cuda.is_available() else "cpu"

def setup_model():
    weights = models.DenseNet201_Weights.IMAGENET1K_V1
    model = models.densenet201(weights=weights)

    # freeze convolutional backbone
    for p in model.features.parameters():
        p.requires_grad = False

    model.classifier = nn.Linear(model.classifier.in_features, NUM_CLASSES) # 1920 -> 7, defines new classifier head
    
    return model.to(device)

def compute_class_weights(train_labels, num_classes=NUM_CLASSES):
    """Inverse-frequency weights: N / (K * n_c). Pass TRAINING labels only (ints 0..K-1)."""
    labels = torch.as_tensor(train_labels, dtype=torch.long)
    counts = torch.bincount(labels, minlength=num_classes).float()
    return (len(labels) / (num_classes * counts.clamp(min=1))).to(device)

def setup_training(model, class_weights=None, lr=1e-3, weight_decay=1e-2):
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    trainable = [p for p in model.parameters() if p.requires_grad] # should only pull classifier layer
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
    return criterion, optimizer

def set_train_mode(model):
    """model.train(), but keep a fully frozen backbone (and its BatchNorm stats) in eval mode."""
    model.train()
    features = getattr(model, "features", None)
    if features is not None and not any(p.requires_grad for p in features.parameters()):
        features.eval()


def train_loop(dataloader, model, criterion, optimizer):
    set_train_mode(model)

    loss_sum, weight_sum = 0.0, 0.0
    all_preds, all_labels = [], []


    for batch, (images, labels) in enumerate(dataloader):
        logits = model(images)
        loss = criterion(logits, labels) # get loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # A weighted mean loss is normalized by the sum of sample weights
        if criterion.weight is None:
            batch_weight = labels.size(0)
        else:
            batch_weight = criterion.weight[labels].sum().item()
        loss_sum += loss.item() * batch_weight
        weight_sum += batch_weight

        all_preds.extend(logits.argmax(dim=1).cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    return {
        "loss": loss_sum / weight_sum,
        "acc": sum(p == y for p, y in zip(all_preds, all_labels)) / len(all_labels),
        "bal_acc": balanced_accuracy_score(all_labels, all_preds),
        "macro_f1": f1_score(all_labels, all_preds, average="macro", zero_division=0),
        "preds": all_preds,
        "labels": all_labels,
    }


    