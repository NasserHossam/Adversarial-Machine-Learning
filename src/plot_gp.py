"""Figures for Step 3: GP evolution curve and examples of the best program on unseen test images."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from config import RESULTS_DIR, FIG_DIR, CLASSES
from common import load_baseline

log = json.load(open(RESULTS_DIR / "gp_log.json"))
prog = json.load(open(RESULTS_DIR / "step3_gp.json"))["best_program"]
plt.figure(figsize=(6, 4))
plt.plot([r["gen"] for r in log], [r["max"] for r in log], label="best in population")
plt.plot([r["gen"] for r in log], [r["avg"] for r in log], label="population average")
plt.xlabel("generation"); plt.ylabel("fitness (higher = better)")
plt.title("GP evolution on 50 validation images"); plt.legend(); plt.tight_layout()
plt.savefig(FIG_DIR / "gp_evolution.png", dpi=130)

d = np.load(RESULTS_DIR / "gp_adv.npz")
model = load_baseline()
probs = lambda a: torch.softmax(model(torch.from_numpy(a).float()), 1).numpy()
p_clean, p_adv = probs(d["x"]), probs(d["adv"])
ok = np.where(d["success"])[0][:5]
fig, ax = plt.subplots(3, len(ok), figsize=(2.6 * len(ok), 8.4))
for j, i in enumerate(ok):
    y, ya = d["y"][i], p_adv[i].argmax()
    diff = d["adv"][i, 0] - d["x"][i, 0]
    ax[0, j].imshow(d["x"][i, 0], cmap="gray", vmin=0, vmax=1)
    ax[0, j].set_title(f"Original\n{CLASSES[y]} ({p_clean[i, y]:.2f})", fontsize=9)
    ax[1, j].imshow(d["adv"][i, 0], cmap="gray", vmin=0, vmax=1)
    ax[1, j].set_title(f"GP adversarial\n{CLASSES[ya]} ({p_adv[i, ya]:.2f})", fontsize=9)
    ax[2, j].imshow(diff, cmap="seismic", vmin=-0.1, vmax=0.1)
    ax[2, j].set_title(f"Difference\nL2={np.linalg.norm(diff):.2f}", fontsize=9)
for a in ax.flat:
    a.axis("off")
fig.suptitle(f"Best GP program (unseen test images): {prog}", fontsize=10)
plt.tight_layout(); plt.savefig(FIG_DIR / "gp_examples.png", dpi=130)
print("saved figures")
