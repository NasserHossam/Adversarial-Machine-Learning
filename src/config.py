"""Shared settings for every experiment (fixed for reproducibility)."""
import os
from pathlib import Path
import random
import numpy as np
import torch

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
# Datasets live in a short path to avoid the Windows 260-char path limit
DATA_DIR = Path(os.environ.get("FMNIST_DATA_DIR", Path.home() / "datasets"))
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
MODEL_DIR = ROOT / "models"

# Attack budget (pixels are in [0, 1])
EPSILON = 0.1          # L-infinity perturbation limit
N_ATTACK_SAMPLES = 100  # fixed test images used for ALL attacks
N_GP_EVOLVE = 50        # images used to evolve the GP program (from validation split)

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


for d in (DATA_DIR, RESULTS_DIR, FIG_DIR, MODEL_DIR):
    d.mkdir(exist_ok=True)
