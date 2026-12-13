"""Model-agnostic training / evaluation utilities shared by both models."""
import copy
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, f1_score

from .config import DEVICE, NUM_CLASSES


def compute_class_weights(train_labels, num_classes=NUM_CLASSES):
    """Inverse-frequency weights: N / (K * n_c). Pass training labels only (ints 0..K-1)."""
    # np.array copies so read only inputs (pandas .values) don't trigger a non-writable tensor warning
    labels = torch.from_numpy(np.array(train_labels, dtype=np.int64))
    counts = torch.bincount(labels, minlength=num_classes).float()
    return (len(labels) / (num_classes * counts.clamp(min=1))).to(DEVICE)


def setup_training(model, class_weights=None, lr=1e-3, weight_decay=1e-2):
    criterion = nn.CrossEntropyLoss(weight=class_weights) # weighted cross entropy
    trainable = [p for p in model.parameters() if p.requires_grad]  # should only pull classifier layer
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
    all_preds, all_labels, all_probs = [], [], []

    for batch, (images, labels) in enumerate(dataloader):
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        logits = model(images)
        loss = criterion(logits, labels)  # get loss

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

        all_preds.extend(logits.argmax(dim=1).cpu().tolist()) # class prediction is the index of logit with max value
        all_labels.extend(labels.cpu().tolist())
        all_probs.extend(logits.detach().softmax(dim=1).cpu().tolist())  # per-class probabilities (for AUROC / thresholds)

    # return summary of loss, accuracy, f1, and set of predictions and labels
    return {
        "loss": loss_sum / weight_sum,
        "acc": sum(p == y for p, y in zip(all_preds, all_labels)) / len(all_labels),
        "bal_acc": balanced_accuracy_score(all_labels, all_preds),
        "macro_f1": f1_score(all_labels, all_preds, average="macro", zero_division=0),
        "preds": all_preds,
        "labels": all_labels,
        "probs": all_probs,
    }


@torch.no_grad()

def evaluate(dataloader, model, criterion):
    model.eval()
    loss_sum, weight_sum = 0.0, 0.0
    all_preds, all_labels, all_probs = [], [], []

    for images, labels in dataloader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        logits = model(images)
        loss = criterion(logits, labels)

        batch_weight = labels.size(0) if criterion.weight is None else criterion.weight[labels].sum().item()
        loss_sum += loss.item() * batch_weight
        weight_sum += batch_weight

        all_preds.extend(logits.argmax(dim=1).cpu().tolist())
        all_labels.extend(labels.cpu().tolist())
        all_probs.extend(logits.softmax(dim=1).cpu().tolist())

    return {
        "loss": loss_sum / weight_sum,
        "acc": sum(p == y for p, y in zip(all_preds, all_labels)) / len(all_labels),
        "bal_acc": balanced_accuracy_score(all_labels, all_preds),
        "macro_f1": f1_score(all_labels, all_preds, average="macro", zero_division=0),
        "preds": all_preds,
        "labels": all_labels,
        "probs": all_probs,
    }


def fit(model, train_dl, valid_dl, criterion, optimizer, epochs=40, patience=8, lr_patience=3, lr_factor=0.1, ckpt_path=None):
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=lr_factor, patience=lr_patience)
    history, best_f1, best_state, bad_epochs = [], -1.0, None, 0

    for epoch in range(1, epochs + 1):
        tr = train_loop(train_dl, model, criterion, optimizer)
        va = evaluate(valid_dl, model, criterion)
        scheduler.step(va["loss"])

        history.append({"epoch": epoch,
                        **{f"train_{k}": v for k, v in tr.items() if k not in ("preds", "labels", "probs")},
                        **{f"valid_{k}": v for k, v in va.items() if k not in ("preds", "labels", "probs")},
                        "lr": optimizer.param_groups[0]["lr"]})
        print(f"[{epoch:02d}] train loss {tr['loss']:.3f} f1 {tr['macro_f1']:.3f} | "
              f"valid loss {va['loss']:.3f} acc {va['acc']:.3f} bal_acc {va['bal_acc']:.3f} f1 {va['macro_f1']:.3f}")

        if va["macro_f1"] > best_f1:
            best_f1, bad_epochs = va["macro_f1"], 0
            best_state = copy.deepcopy(model.state_dict())
            if ckpt_path:
                torch.save(best_state, ckpt_path)
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"Early stopping at epoch {epoch} (best valid macro-F1 {best_f1:.3f})")
                break

    model.load_state_dict(best_state)   # restore best weights
    return history
