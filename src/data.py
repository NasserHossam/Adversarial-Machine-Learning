"""Fashion-MNIST loading with a fixed train/validation/test split.

- train (50k): train classifiers
- val   (10k): early checks + GP evolution images (never the test set)
- test  (10k): held out; attack samples are drawn only from here
"""
import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms
from config import DATA_DIR, SEED

_tf = transforms.ToTensor()  # keeps pixels in [0, 1]


def get_datasets():
    full_train = datasets.FashionMNIST(DATA_DIR, train=True, download=True, transform=_tf)
    test = datasets.FashionMNIST(DATA_DIR, train=False, download=True, transform=_tf)
    g = torch.Generator().manual_seed(SEED)
    train, val = random_split(full_train, [50_000, 10_000], generator=g)
    return train, val, test


def get_loaders(batch_size=128):
    train, val, test = get_datasets()
    return (DataLoader(train, batch_size=batch_size, shuffle=True),
            DataLoader(val, batch_size=512),
            DataLoader(test, batch_size=512))
