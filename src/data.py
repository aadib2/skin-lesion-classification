"""Dataset, transforms, split loading and DataLoaders."""
import os

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import kagglehub

from .config import (BATCH_SIZE, IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE,
                     KAGGLE_DATASET, LABEL_MAP, SPLITS_DIR)


def get_data_dir():
    """Download (or reuse the cached copy of) HAM10000 via kagglehub and return its path."""
    return kagglehub.dataset_download(KAGGLE_DATASET)


def build_image_paths(data_dir):
    """Map image_id -> full path (images are split across two folders)."""
    image_paths = {}
    for root, dirs, files in os.walk(data_dir):
        for file in files:
            if file.endswith('.jpg'):
                image_id = os.path.splitext(file)[0]
                image_paths[image_id] = os.path.join(root, file)
    return image_paths


class HAM10000(Dataset):
    def __init__(self, dataframe, label_map, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform
        self.label_map = label_map

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # locate row in metadata
        row = self.df.iloc[idx]

        # get img path (stored already)
        path = row['image_path']

        image = Image.open(path).convert('RGB')
        label = self.label_map[row['dx']]  # get label (int) associated with dx

        if self.transform:
            image = self.transform(image)
        return image, label


# define transforms
transform_train = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),  # 224 x 224 dimension
    transforms.RandomHorizontalFlip(),  # adding augmentations
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),  # convert to pt tensor format
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
])

transform_test = transforms.Compose([
    transforms.Resize([IMG_SIZE, IMG_SIZE]),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
])


def load_splits(data_dir=None, splits_dir=SPLITS_DIR):
    """Read the saved train/valid/test CSVs (written by notebook 01) and attach image paths."""
    if data_dir is None:
        data_dir = get_data_dir()
    image_paths = build_image_paths(data_dir)

    splits = []
    for name in ['train', 'valid', 'test']:
        df = pd.read_csv(os.path.join(splits_dir, f'{name}.csv'))
        df['image_path'] = df['image_id'].map(image_paths)
        assert df['image_path'].notnull().all(), f"missing image paths in {name} split"
        splits.append(df)
    return tuple(splits)


def make_datasets(train_df, valid_df, test_df, label_map=LABEL_MAP):
    training_data = HAM10000(train_df, label_map=label_map, transform=transform_train)
    valid_data = HAM10000(valid_df, label_map=label_map, transform=transform_test)
    test_data = HAM10000(test_df, label_map=label_map, transform=transform_test)
    return training_data, valid_data, test_data


def make_dataloaders(training_data, valid_data, test_data, batch_size=BATCH_SIZE):
    # loading follows https://docs.pytorch.org/tutorials/intermediate/intermediate_data_loading_tutorial.html
    # pin memory enables faster CPU-to-GPU data transfers
    pinmem = torch.cuda.is_available()

    train_dl = DataLoader(training_data, batch_size, shuffle=True, num_workers=0, pin_memory=pinmem)
    valid_dl = DataLoader(valid_data, batch_size, shuffle=False, num_workers=0, pin_memory=pinmem)
    test_dl = DataLoader(test_data, batch_size, shuffle=False, num_workers=0, pin_memory=pinmem)
    
    return train_dl, valid_dl, test_dl
