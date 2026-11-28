"""Step 4a: train the extra ensemble members and the stacking combiner."""
import pickle
import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from config import EPSILON, SEED, MODEL_DIR, set_seed
from data import get_loaders
from ensemble import MEMBERS, Ensemble


def train(model, train_loader, val_loader, epochs, noise=0.0):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    for ep in range(epochs):
        model.train(); t0 = time.time()
        for x, y in train_loader:
            if noise:  # random +-EPS sign noise, like the attack budget
                x = (x + noise * torch.randint(0, 2, x.shape).float().mul(2).sub(1)).clamp(0, 1)
            opt.zero_grad(); loss_fn(model(x), y).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            acc = np.mean([(model(x).argmax(1) == y).float().mean().item() for x, y in val_loader])
        print(f"  epoch {ep+1}/{epochs} val_acc={acc:.4f} ({time.time()-t0:.0f}s)", flush=True)
    return model.eval()


def main():
    train_loader, val_loader, _ = get_loaders()
    plan = {"wide_cnn": dict(epochs=8), "mlp": dict(epochs=15), "noisy_cnn": dict(epochs=8, noise=EPSILON)}
    for i, (name, kw) in enumerate(plan.items()):
        if (MODEL_DIR / f"{name}.pt").exists():
            print(f"{name}: already trained, skipping"); continue
        set_seed(SEED + i + 1)  # different seed per member -> more diversity
        print(f"Training {name} {kw}")
        m = train(MEMBERS[name](), train_loader, val_loader, **kw)
        torch.save(m.state_dict(), MODEL_DIR / f"{name}.pt")

    # Stacking combiner: fit on VALIDATION member probabilities (never on test)
    ens = Ensemble("soft")
    with torch.no_grad():
        feats, labels = [], []
        for x, y in val_loader:
            P = ens.member_probs(x)
            feats.append(P.permute(1, 0, 2).reshape(len(x), -1).numpy()); labels.append(y.numpy())
    stacker = LogisticRegression(max_iter=2000).fit(np.concatenate(feats), np.concatenate(labels))
    pickle.dump(stacker, open(MODEL_DIR / "stacker.pkl", "wb"))
    print("Saved stacker.")


if __name__ == "__main__":
    main()
