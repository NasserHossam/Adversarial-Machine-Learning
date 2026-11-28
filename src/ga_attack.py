"""Step 2: Genetic Algorithm black-box adversarial attack.

Chromosome : real vector of RES x RES genes in [-EPS, EPS] (default 14x14 = 196 genes),
             upsampled to the 28x28 image (each gene controls a 2x2 pixel block).
             -> the L-inf limit is enforced by construction; the lower-dimensional
                search space makes black-box search far more query-efficient.
Init       : random "corner" vectors (each gene = +EPS or -EPS); under an L-inf limit
             the strongest perturbations lie at these extremes.
Fitness    : (minimised)  max(margin, -KAPPA) + LAMBDA * ||delta||_2 / ||EPS||_2
             margin = p_true - max p_other  (<0 means misclassified).
             Before success the margin term dominates (push towards misclassification);
             after success it is clipped, so evolution shrinks the perturbation.
Selection  : tournament (k=3) + elitism (2 best copied unchanged)
Crossover  : uniform crossover (each pixel taken from either parent), prob 0.7
Mutation   : Gaussian noise (sigma = EPS/2) on each gene with prob 0.05, then clipped
Budget     : pop 50 x max 100 generations = max 5000 model queries per image;
             stop REFINE_GENS generations after the first successful individual.
"""
import json
import time
import numpy as np
from config import EPSILON, SEED, RESULTS_DIR, set_seed
from common import load_target, suffix, clean_correct, load_step1, get_images, QueryCounter, margin, norms

POP, GENS, ELITE, TOURN_K = 50, 100, 2, 3
RES = 14  # chromosome resolution (28 = one gene per pixel)
P_CX, P_MUT, SIGMA = 0.7, 0.05, EPSILON / 2
LAMBDA, KAPPA, REFINE_GENS = 0.1, 0.05, 20
EPS_L2 = EPSILON * np.sqrt(784)  # L2 norm of the largest allowed perturbation


def decode(genes):
    """Chromosome [N,1,RES,RES] -> pixel perturbation [N,1,28,28]."""
    k = 28 // RES
    return genes.repeat(k, axis=2).repeat(k, axis=3)


def fitness(qc, x, y, pop):
    delta = decode(pop)
    adv = np.clip(x[None] + delta, 0, 1)
    m = margin(qc.probs(adv), y)
    l2 = np.linalg.norm(delta.reshape(len(pop), -1), axis=1)
    return np.maximum(m, -KAPPA) + LAMBDA * l2 / EPS_L2, m


def tournament(rng, fit, n):
    cand = rng.integers(0, len(fit), (n, TOURN_K))
    return cand[np.arange(n), fit[cand].argmin(1)]


def ga_attack(qc, x, y, rng):
    pop = (rng.choice([-1, 1], (POP, 1, RES, RES)) * EPSILON).astype(np.float32)
    fit, m = fitness(qc, x, y, pop)
    best_hist, first_success, q0 = [], None, qc.queries
    for gen in range(GENS):
        order = fit.argsort()
        elite = pop[order[:ELITE]]
        n_child = POP - ELITE
        p1 = pop[tournament(rng, fit, n_child)]
        p2 = pop[tournament(rng, fit, n_child)]
        mask = rng.random(p1.shape) < 0.5
        do_cx = (rng.random(n_child) < P_CX)[:, None, None, None]
        child = np.where(do_cx & mask, p2, p1)
        mut = rng.random(child.shape) < P_MUT
        child = child + mut * rng.normal(0, SIGMA, child.shape).astype(np.float32)
        child = np.clip(child, -EPSILON, EPSILON)
        cf, cm = fitness(qc, x, y, child)
        pop = np.concatenate([elite, child])
        fit = np.concatenate([fit[order[:ELITE]], cf])
        m = np.concatenate([m[order[:ELITE]], cm])
        best_hist.append(float(fit.min()))
        if first_success is None and (m < 0).any():
            first_success = (gen, qc.queries - q0)
        if first_success and gen - first_success[0] >= REFINE_GENS:
            break
    # Best individual: prefer successful ones, then smallest fitness
    ok = m < 0
    idx = np.where(ok)[0][fit[ok].argmin()] if ok.any() else fit.argmin()
    return decode(pop[idx:idx+1])[0], bool(ok[idx]), first_success, qc.queries - q0, best_hist


def random_search(qc, x, y, rng, budget):
    """Reference attack: random sign noise at EPS, same query budget as the GA."""
    for start in range(0, budget, POP):
        d = (rng.choice([-1, 1], (POP, *x.shape)) * EPSILON).astype(np.float32)
        m = margin(qc.probs(np.clip(x[None] + d, 0, 1)), y)
        if (m < 0).any():
            return True, start + int(np.argmax(m < 0)) + 1
    return False, budget


def main(n_images=None, target="baseline"):
    set_seed()
    info = load_step1()
    idx = info["attack_test_indices"][:n_images]
    X, Y = get_images("test", idx)
    model = load_target(target)
    clean_ok = clean_correct(model, X, Y)
    rng = np.random.default_rng(SEED)

    qc = QueryCounter(model)
    deltas, success, q_first, q_total, hists = [], [], [], [], []
    t0 = time.time()
    for i, (x, y) in enumerate(zip(X, Y)):
        d, ok, fs, q, h = ga_attack(qc, x, y, rng)
        deltas.append(d); success.append(ok); q_total.append(q); hists.append(h)
        q_first.append(fs[1] if fs else None)
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(X)} images  success so far={np.mean(success):.2f}  ({time.time()-t0:.0f}s)")
    ga_time = time.time() - t0
    deltas = np.array(deltas); success = np.array(success)
    adv = np.clip(X + deltas, 0, 1)
    real_delta = adv - X  # after [0,1] clipping
    linf, l2 = norms(real_delta)

    rqc = QueryCounter(model)
    rs = [random_search(rqc, x, y, rng, 5000) for x, y in zip(X, Y)]

    qf = [q for q in q_first if q is not None]
    summary = {
        "target": target, "n_images": len(X), "epsilon": EPSILON,
        "target_clean_acc_100": float(clean_ok.mean()),
        # success measured only on images the target got right when clean
        "attack_success_rate_on_clean_correct": float(success[clean_ok].mean()),
        "adv_accuracy": float(1 - success.mean()),
        "params": dict(res=RES, pop=POP, max_gens=GENS, elite=ELITE, tournament_k=TOURN_K, p_cx=P_CX,
                       p_mut=P_MUT, sigma=SIGMA, lam=LAMBDA, kappa=KAPPA, refine_gens=REFINE_GENS),
        "ga_attack_success_rate": float(success.mean()),
        "baseline_adv_accuracy_ga": float(1 - success.mean()),
        "ga_mean_queries_total": float(np.mean(q_total)),
        "ga_mean_queries_to_first_success": float(np.mean(qf)) if qf else None,
        "ga_median_queries_to_first_success": float(np.median(qf)) if qf else None,
        "ga_linf_mean_success": float(linf[success].mean()) if success.any() else None,
        "ga_l2_mean_success": float(l2[success].mean()) if success.any() else None,
        "ga_runtime_s": ga_time,
        "random_search_success_rate": float(np.mean([r[0] for r in rs])),
        "random_search_mean_queries": float(np.mean([r[1] for r in rs])),
    }
    print(json.dumps(summary, indent=2))
    if n_images is None:
        json.dump(summary, open(RESULTS_DIR / f"step2_ga{suffix(target)}.json", "w"), indent=2)
        np.savez_compressed(RESULTS_DIR / f"ga_adv{suffix(target)}.npz", indices=np.array(idx), x=X, y=Y, adv=adv,
                            success=success, q_total=np.array(q_total),
                            hist=np.array([np.pad(h, (0, GENS - len(h)), "edge") for h in hists]))
    return summary


if __name__ == "__main__":
    import sys  # usage: python ga_attack.py [n_images] [baseline|soft|hard|stack]
    nums = [int(a) for a in sys.argv[1:] if a.isdigit()]
    tgt = [a for a in sys.argv[1:] if not a.isdigit()]
    main(nums[0] if nums else None, tgt[0] if tgt else "baseline")
