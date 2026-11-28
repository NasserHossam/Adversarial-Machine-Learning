"""Figures for Step 2: example adversarial images and GA convergence."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from config import RESULTS_DIR, FIG_DIR, CLASSES
from common import load_baseline

d = np.load(RESULTS_DIR / "ga_adv.npz")
model = load_baseline()
probs = lambda a: torch.softmax(model(torch.from_numpy(a).float()), 1).numpy()
p_clean, p_adv = probs(d["x"]), probs(d["adv"])

ok = np.where(d["success"])[0][:5]
fig, ax = plt.subplots(3, len(ok), figsize=(2.6 * len(ok), 8))
for j, i in enumerate(ok):
    y, ya = d["y"][i], p_adv[i].argmax()
    diff = d["adv"][i, 0] - d["x"][i, 0]
    ax[0, j].imshow(d["x"][i, 0], cmap="gray", vmin=0, vmax=1)
    ax[0, j].set_title(f"Original\n{CLASSES[y]} ({p_clean[i, y]:.2f})", fontsize=9)
    ax[1, j].imshow(d["adv"][i, 0], cmap="gray", vmin=0, vmax=1)
    ax[1, j].set_title(f"GA adversarial\n{CLASSES[ya]} ({p_adv[i, ya]:.2f})", fontsize=9)
    ax[2, j].imshow(diff, cmap="seismic", vmin=-0.1, vmax=0.1)
    ax[2, j].set_title(f"Difference\nL2={np.linalg.norm(diff):.2f}", fontsize=9)
for a in ax.flat:
    a.axis("off")
plt.tight_layout(); plt.savefig(FIG_DIR / "ga_examples.png", dpi=130)

h = d["hist"]
plt.figure(figsize=(6, 4))
for row in h[:20]:
    plt.plot(row, color="tab:blue", alpha=0.25)
plt.plot(h.mean(0), color="tab:red", lw=2, label="mean over 100 images")
plt.xlabel("generation"); plt.ylabel("best fitness (lower = better)")
plt.title("GA convergence: best fitness per generation")
plt.legend(); plt.tight_layout(); plt.savefig(FIG_DIR / "ga_convergence.png", dpi=130)
print("saved figures")
