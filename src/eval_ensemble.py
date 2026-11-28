"""Step 4b: evaluate members and ensembles on clean inputs and on the GA/GP adversarial
images from Steps 2-3 (crafted against the baseline -> transfer setting)."""
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import RESULTS_DIR, FIG_DIR
from data import get_loaders
from ensemble import MEMBERS, Ensemble, load_member

torch.set_grad_enabled(False)


def predict(model, X):
    return np.concatenate([model(torch.from_numpy(X[i:i + 500])).argmax(1).numpy()
                           for i in range(0, len(X), 500)])


def main():
    _, _, test_loader = get_loaders()
    Xtest = torch.cat([x for x, _ in test_loader]).numpy()
    Ytest = torch.cat([y for _, y in test_loader]).numpy()
    ga, gp = np.load(RESULTS_DIR / "ga_adv.npz"), np.load(RESULTS_DIR / "gp_adv.npz")
    assert (ga["x"] == gp["x"]).all()  # same 100 fixed test images for both attacks
    X100, Y100 = ga["x"], ga["y"]

    models = {n: load_member(n) for n in MEMBERS}
    models.update({f"ensemble_{s}": Ensemble(s) for s in ("soft", "hard", "stack")})

    rows = {}
    for name, m in models.items():
        clean100 = predict(m, X100) == Y100
        r = {"clean_test_acc_10k": float((predict(m, Xtest) == Ytest).mean()),
             "clean_acc_100": float(clean100.mean())}
        for atk, d in (("ga", ga), ("gp", gp)):
            adv_ok = predict(m, d["adv"]) == Y100
            r[f"{atk}_adv_acc"] = float(adv_ok.mean())
            # success rate among images this model got right when clean
            r[f"{atk}_attack_success"] = float((~adv_ok[clean100]).mean())
        rows[name] = r
        print(f"{name:15s} " + "  ".join(f"{k}={v:.3f}" for k, v in r.items()))
    json.dump(rows, open(RESULTS_DIR / "step4_ensemble.json", "w"), indent=2)

    names = list(rows)
    x = np.arange(len(names)); w = 0.27
    plt.figure(figsize=(10, 4.5))
    for k, (key, lab) in enumerate((("clean_acc_100", "clean"), ("ga_adv_acc", "GA adversarial"),
                                    ("gp_adv_acc", "GP adversarial"))):
        plt.bar(x + (k - 1) * w, [rows[n][key] for n in names], w, label=lab)
    plt.xticks(x, names, rotation=20); plt.ylim(0, 1.05)
    plt.ylabel("accuracy on the 100 fixed test images")
    plt.title("Adversarial images crafted against the baseline: transfer to other models / ensembles")
    plt.legend(); plt.tight_layout(); plt.savefig(FIG_DIR / "ensemble_transfer.png", dpi=130)


if __name__ == "__main__":
    main()
