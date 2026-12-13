"""Shared configuration: seeds, device, labels, preprocessing constants and paths."""
import random
from pathlib import Path

import numpy as np
import torch

# ---- reproducibility ----
SEED = 553

def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- dataset / labels ----
KAGGLE_DATASET = "kmader/skin-cancer-mnist-ham10000"

# for multiclass
CLASSES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']  # sorted dx codes
LABEL_MAP = {label: idx for idx, label in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)

# for binary class setup
MALIGNANT_DX = ['mel', 'bcc', 'akiec']
BINARY_CLASSES = ['benign', 'malignant']
NUM_BINARY_CLASSES = len(BINARY_CLASSES)
BINARY_LABEL_MAP = {label: int(label in MALIGNANT_DX) for label in CLASSES}  # 0 = benign, 1 = malignant

DX_FULL_NAMES = {
    'nv': 'Melanocytic nevi',
    'mel': 'Melanoma',
    'bkl': 'Benign keratosis-like lesions',
    'bcc': 'Basal cell carcinoma',
    'akiec': 'Actinic keratoses',
    'vasc': 'Vascular lesions',
    'df': 'Dermatofibroma'
}

# ---- preprocessing ----
IMG_SIZE = 224
# ImageNet normalization since DenseNet201 expects it (used for both models)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

BATCH_SIZE = 64

# ---- paths (relative to repo root) ----
ROOT_DIR = Path(__file__).resolve().parent.parent
SPLITS_DIR = ROOT_DIR / "splits"
RESULTS_DIR = ROOT_DIR / "results"
