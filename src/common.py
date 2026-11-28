"""Helpers shared by all attack/evaluation steps."""
import json
import numpy as np
import torch
from config import MODEL_DIR, RESULTS_DIR
from data import get_datasets
from models import BaselineCNN

torch.set_grad_enabled(False)  # black-box attacks: we only query the model


def load_baseline():
    m = BaselineCNN()
    m.load_state_dict(torch.load(MODEL_DIR / "baseline_cnn.pt"))
    return m.eval()


def load_target(name="baseline"):
    """'baseline' or an ensemble strategy: 'soft', 'hard', 'stack'."""
    if name == "baseline":
        return load_baseline()
    from ensemble import Ensemble
    return Ensemble(name).eval()


def suffix(target):
    return "" if target == "baseline" else f"_{target}"


def clean_correct(model, X, Y):
    return (model(torch.from_numpy(X)).argmax(1).numpy() == Y)


def load_step1():
    return json.load(open(RESULTS_DIR / "step1_baseline.json"))


def get_images(split, indices):
    """Return (X [N,1,28,28] float32 numpy, y [N] int numpy) for the given indices."""
    train, val, test = get_datasets()
    ds = {"val": val, "test": test}[split]
    xs, ys = zip(*(ds[i] for i in indices))
    return torch.stack(xs).numpy(), np.array(ys)


class QueryCounter:
    """Wraps a model; every image passed through it counts as one query."""
    def __init__(self, model):
        self.model, self.queries = model, 0

    def probs(self, x_np):
        self.queries += len(x_np)
        return torch.softmax(self.model(torch.from_numpy(x_np).float()), 1).numpy()


def margin(probs, y):
    """p_true - max p_other. Negative => misclassified."""
    p = probs.copy()
    rows = np.arange(len(p))
    y = np.broadcast_to(y, rows.shape)  # y may be one label or one label per row
    p_true = p[rows, y].copy()
    p[rows, y] = -1
    return p_true - p.max(1)


def norms(delta):
    d = delta.reshape(len(delta), -1)
    return np.abs(d).max(1), np.linalg.norm(d, axis=1)
