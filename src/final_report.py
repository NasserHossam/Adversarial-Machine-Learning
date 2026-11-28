"""Step 5: collect every experiment into final tables (Markdown + JSON) and figures."""
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import RESULTS_DIR, FIG_DIR, CLASSES
from common import load_target, suffix, norms

torch.set_grad_enabled(False)
TARGETS = ["baseline", "soft", "hard", "stack"]
LABEL = {"baseline": "Baseline CNN", "soft": "Ensemble (soft vote)",
         "hard": "Ensemble (hard vote)", "stack": "Ensemble (stacking)"}
load = lambda f: json.load(open(RESULTS_DIR / f))
pct = lambda v: f"{100 * v:.0f}%"


def main():
    s4 = load("step4_ensemble.json")
    key4 = {"baseline": "baseline", "soft": "ensemble_soft", "hard": "ensemble_hard", "stack": "ensemble_stack"}
    rows = {}
    for t in TARGETS:
        ga, gp = load(f"step2_ga{suffix(t)}.json"), load(f"step3_gp{suffix(t)}.json")
        ga_npz, gp_npz = np.load(RESULTS_DIR / f"ga_adv{suffix(t)}.npz"), np.load(RESULTS_DIR / f"gp_adv{suffix(t)}.npz")
        _, ga_l2 = norms(ga_npz["adv"] - ga_npz["x"]); ga_inf, _ = norms(ga_npz["adv"] - ga_npz["x"])
        gp_inf, gp_l2 = norms(gp_npz["adv"] - gp_npz["x"])
        ok_ga, ok_gp = ga_npz["success"], gp_npz["success"]
        r4 = s4[key4[t]]
        rows[t] = {
            "clean_test_acc_10k": r4["clean_test_acc_10k"],
            "clean_acc_100": ga.get("target_clean_acc_100", 1.0),
            # direct attacks (crafted against this target)
            "ga_success": ga.get("attack_success_rate_on_clean_correct", ga["ga_attack_success_rate"]),
            "ga_adv_acc": ga.get("adv_accuracy", 1 - ga["ga_attack_success_rate"]),
            "ga_median_queries_first_success": ga["ga_median_queries_to_first_success"],
            "ga_mean_queries_total": ga["ga_mean_queries_total"],
            "ga_runtime_s": ga["ga_runtime_s"],
            "ga_linf": float(ga_inf[ok_ga].mean()) if ok_ga.any() else None,
            "ga_l2": float(ga_l2[ok_ga].mean()) if ok_ga.any() else None,
            "gp_program": gp["best_program"],
            "gp_success": gp.get("attack_success_rate_on_clean_correct", gp["test_attack_success_rate"]),
            "gp_adv_acc": gp.get("adv_accuracy", 1 - gp["test_attack_success_rate"]),
            "gp_evolution_queries": gp["evolution_queries"], "gp_evolution_time_s": gp["evolution_time_s"],
            "gp_linf": float(gp_inf[ok_gp].mean()) if ok_gp.any() else None,
            "gp_l2": float(gp_l2[ok_gp].mean()) if ok_gp.any() else None,
            # transfer: images crafted against the BASELINE (Steps 2-3)
            "transfer_ga_adv_acc": r4["ga_adv_acc"], "transfer_gp_adv_acc": r4["gp_adv_acc"],
        }
    json.dump(rows, open(RESULTS_DIR / "final_summary.json", "w"), indent=2)

    f = lambda v, d=2: "-" if v is None else f"{v:.{d}f}"
    md = ["# Final results (100 fixed test images, L-inf budget EPS = 0.1)\n",
          "## Accuracy",
          "| Model | Clean acc (10k test) | Adv. acc - GA (direct) | Adv. acc - GP (direct) | Adv. acc - GA (transfer from baseline) | Adv. acc - GP (transfer from baseline) |",
          "|---|---|---|---|---|---|"]
    for t, r in rows.items():
        md.append(f"| {LABEL[t]} | {100*r['clean_test_acc_10k']:.1f}% | {pct(r['ga_adv_acc'])} | {pct(r['gp_adv_acc'])} | "
                  f"{pct(r['transfer_ga_adv_acc'])} | {pct(r['transfer_gp_adv_acc'])} |")
    md += ["\n## Attacks crafted directly against each model",
           "| Target | GA success | GA median queries to 1st success | GA mean queries | GA L-inf / L2 | GP success | GP evolution queries | GP L-inf / L2 | Best GP program |",
           "|---|---|---|---|---|---|---|---|---|"]
    for t, r in rows.items():
        md.append(f"| {LABEL[t]} | {pct(r['ga_success'])} | {f(r['ga_median_queries_first_success'], 0)} | "
                  f"{r['ga_mean_queries_total']:.0f} | {f(r['ga_linf'])} / {f(r['ga_l2'])} | {pct(r['gp_success'])} | "
                  f"{r['gp_evolution_queries']:,} (+1 per image) | {f(r['gp_linf'])} / {f(r['gp_l2'])} | `{r['gp_program']}` |")
    md.append("\nSuccess rate = fraction of images the target classified correctly when clean that the attack "
              "turned into a misclassification. Adversarial accuracy = accuracy on all 100 attacked images.")
    open(RESULTS_DIR / "final_table.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))

    # Figure 1: adversarial accuracy, direct vs transfer
    x = np.arange(len(TARGETS)); w = 0.16
    series = [("clean_acc_100", "clean"), ("ga_adv_acc", "GA direct"), ("gp_adv_acc", "GP direct"),
              ("transfer_ga_adv_acc", "GA transfer"), ("transfer_gp_adv_acc", "GP transfer")]
    plt.figure(figsize=(10, 4.8))
    for k, (key, lab) in enumerate(series):
        b = plt.bar(x + (k - 2) * w, [rows[t][key] for t in TARGETS], w, label=lab,
                    hatch="//" if "transfer" in key else None, edgecolor="white")
    plt.xticks(x, [LABEL[t] for t in TARGETS]); plt.ylim(0, 1.05)
    plt.ylabel("accuracy on the 100 fixed test images")
    plt.title("Robustness: attacks crafted directly vs. transferred from the baseline (EPS = 0.1)")
    plt.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    plt.tight_layout(); plt.savefig(FIG_DIR / "final_comparison.png", dpi=130)

    # Figure 2: query cost
    plt.figure(figsize=(6.5, 4))
    plt.bar(x - 0.2, [rows[t]["ga_mean_queries_total"] for t in TARGETS], 0.4, label="GA: mean queries per image")
    plt.bar(x + 0.2, [rows[t]["gp_evolution_queries"] / 100 for t in TARGETS], 0.4,
            label="GP: evolution queries / 100 test images + 1")
    plt.xticks(x, [LABEL[t].replace(" (", "\n(") for t in TARGETS], fontsize=8)
    plt.ylabel("model queries"); plt.title("Computational cost (model queries)")
    plt.legend(fontsize=8); plt.tight_layout(); plt.savefig(FIG_DIR / "final_queries.png", dpi=130)

    # Figure 3: examples against the soft-vote ensemble
    model = load_target("soft")
    ga, gp = np.load(RESULTS_DIR / "ga_adv_soft.npz"), np.load(RESULTS_DIR / "gp_adv_soft.npz")
    pred = lambda a: model(torch.from_numpy(a)).argmax(1).numpy()
    pga, pgp, pc = pred(ga["adv"]), pred(gp["adv"]), pred(ga["x"])
    both = np.where(ga["success"] & gp["success"] & (pc == ga["y"]))[0]
    pick = list(both[:4]) or list(np.where(ga["success"])[0][:4])
    fig, ax = plt.subplots(len(pick), 5, figsize=(11, 2.5 * len(pick)))
    ax = np.atleast_2d(ax)
    for r, i in enumerate(pick):
        panels = [(ga["x"][i, 0], f"Original: {CLASSES[ga['y'][i]]}", "gray"),
                  (ga["adv"][i, 0], f"GA -> {CLASSES[pga[i]]}", "gray"),
                  (ga["adv"][i, 0] - ga["x"][i, 0], "GA difference", "seismic"),
                  (gp["adv"][i, 0], f"GP -> {CLASSES[pgp[i]]}", "gray"),
                  (gp["adv"][i, 0] - gp["x"][i, 0], "GP difference", "seismic")]
        for c, (img, title, cmap) in enumerate(panels):
            kw = dict(vmin=-0.1, vmax=0.1) if cmap == "seismic" else dict(vmin=0, vmax=1)
            ax[r, c].imshow(img, cmap=cmap, **kw); ax[r, c].set_title(title, fontsize=9); ax[r, c].axis("off")
    fig.suptitle("Attacks crafted directly against the soft-vote ensemble", fontsize=11)
    plt.tight_layout(); plt.savefig(FIG_DIR / "ensemble_examples.png", dpi=130)
    print("saved figures")


if __name__ == "__main__":
    main()
