"""Step 1: train the baseline CNN, evaluate on the held-out test set,
and freeze a fixed set of correctly classified test images for all attacks."""
import json
import time
import numpy as np
import torch
import torch.nn as nn
from config import (SEED, EPSILON, N_ATTACK_SAMPLES, N_GP_EVOLVE,
                    MODEL_DIR, RESULTS_DIR, set_seed)
from data import get_datasets, get_loaders
from models import BaselineCNN


@torch.no_grad()
def predict(model, loader):
    model.eval()
    preds, labels = [], []
    for x, y in loader:
        preds.append(model(x).argmax(1)); labels.append(y)
    return torch.cat(preds), torch.cat(labels)


def train(model, train_loader, val_loader, epochs=8):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    for ep in range(epochs):
        model.train(); t0 = time.time()
        for x, y in train_loader:
            opt.zero_grad(); loss_fn(model(x), y).backward(); opt.step()
        p, l = predict(model, val_loader)
        print(f"epoch {ep+1}/{epochs}  val_acc={(p == l).float().mean():.4f}  ({time.time()-t0:.0f}s)")
    return model


def main():
    set_seed()
    train_loader, val_loader, test_loader = get_loaders()
    model = train(BaselineCNN(), train_loader, val_loader)
    torch.save(model.state_dict(), MODEL_DIR / "baseline_cnn.pt")

    p, l = predict(model, test_loader)
    test_acc = (p == l).float().mean().item()
    print(f"\nBaseline clean TEST accuracy: {test_acc:.4f}")

    # Fixed attack set: correctly classified TEST images (same for GA, GP, ensemble)
    rng = np.random.default_rng(SEED)
    correct = torch.nonzero(p == l).squeeze(1).numpy()
    attack_idx = sorted(rng.choice(correct, N_ATTACK_SAMPLES, replace=False).tolist())

    # GP evolution set: correctly classified VALIDATION images (kept separate from test)
    _, val, _ = get_datasets()
    pv, lv = predict(model, torch.utils.data.DataLoader(val, batch_size=512))
    val_correct = torch.nonzero(pv == lv).squeeze(1).numpy()
    gp_idx = sorted(rng.choice(val_correct, N_GP_EVOLVE, replace=False).tolist())

    json.dump({"seed": SEED, "epsilon": EPSILON, "baseline_test_acc": test_acc,
               "attack_test_indices": attack_idx, "gp_evolve_val_indices": gp_idx},
              open(RESULTS_DIR / "step1_baseline.json", "w"), indent=2)
    print(f"Saved {len(attack_idx)} attack indices and {len(gp_idx)} GP-evolve indices.")


if __name__ == "__main__":
    main()
