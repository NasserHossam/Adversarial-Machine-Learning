"""Step 3: Genetic Programming attack - evolve a reusable image-transformation program.

A program P is a strongly typed expression tree that maps a batch of images to images.
It is applied to ANY input image x; the result is projected into the attack budget:
        adv = clip( x + clip(P(x) - x, -EPS, EPS), 0, 1 )
so every evolved program respects the same L-inf limit as the GA.

Terminals : X (the input image), ephemeral float constants in [-1, 1]
Functions : blur, sharpen, edges, shift_right, shift_down, invert, add, sub,
            scale, brighten, contrast, checker, img_max, img_min   (14 image operations)
Fitness   : (maximised) success_rate + 0.1 * near_miss - 0.002 * tree_size
            success_rate = fraction of the 50 EVOLUTION images (validation split) misclassified
            near_miss    = mean(min(0, -margin)) in [-1, 0], rewards getting close to success
            tree_size    = number of nodes  (parsimony pressure against bloat)
Constraints: max tree height 8 (static limit on crossover/mutation)
Evolution : pop 100, 30 generations, tournament k=3, one-point subtree crossover 0.7,
            uniform subtree mutation 0.2, hall of fame keeps the best program.
The best program is then tested on the 100 fixed TEST images (never seen during evolution).
"""
import json
import operator
import random
import time
import numpy as np
from deap import algorithms, base, creator, gp, tools
from config import EPSILON, SEED, RESULTS_DIR, set_seed
from common import load_target, suffix, clean_correct, load_step1, get_images, QueryCounter, margin, norms

POP, GENS, P_CX, P_MUT, TOURN_K, MAX_HEIGHT = 100, 30, 0.7, 0.2, 3, 8
W_NEAR, W_SIZE = 0.1, 0.002


class Img:  # type tags for the strongly typed primitive set
    pass


# ---------------- image operations (all work on batches [N,1,28,28]) ----------------
def _clip(a):
    return np.clip(a, -2.0, 3.0).astype(np.float32)  # keep values bounded / finite


def blur(a):
    p = np.pad(a, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge")
    return sum(p[:, :, i:i + 28, j:j + 28] for i in range(3) for j in range(3)) / 9.0


def sharpen(a):  return _clip(a + (a - blur(a)))
def edges(a):
    gx = np.abs(np.diff(a, axis=3, append=a[:, :, :, -1:]))
    gy = np.abs(np.diff(a, axis=2, append=a[:, :, -1:, :]))
    return _clip(gx + gy)
def shift_right(a): return np.roll(a, 1, axis=3)
def shift_down(a):  return np.roll(a, 1, axis=2)
def invert(a):      return _clip(1.0 - a)
def add(a, b):      return _clip(a + b)
def sub(a, b):      return _clip(a - b)
def scale(a, c):    return _clip(a * c)
def brighten(a, c): return _clip(a + c)
def contrast(a, c):
    m = a.mean(axis=(2, 3), keepdims=True)
    return _clip((a - m) * (1 + c) + m)
_CHECK = ((np.indices((28, 28)).sum(0) % 2) * 2 - 1).astype(np.float32)
def checker(a, c):  return _clip(a + c * _CHECK)
def img_max(a, b):  return np.maximum(a, b)
def img_min(a, b):  return np.minimum(a, b)


def build_pset():
    ps = gp.PrimitiveSetTyped("ATTACK", [Img], Img)
    ps.renameArguments(ARG0="X")
    for f in (blur, sharpen, edges, shift_right, shift_down, invert):
        ps.addPrimitive(f, [Img], Img)
    for f in (add, sub, img_max, img_min):
        ps.addPrimitive(f, [Img, Img], Img)
    for f in (scale, brighten, contrast, checker):
        ps.addPrimitive(f, [Img, float], Img)
    ps.addEphemeralConstant("const", lambda: round(random.uniform(-1, 1), 2), float)
    # float-identity so float-typed subtrees can always be completed by genFull
    ps.addPrimitive(lambda c: c, [float], float, name="f_id")
    return ps


def apply_program(func, X):
    out = func(X.copy())
    if np.isscalar(out) or out.shape != X.shape:   # degenerate program
        out = np.broadcast_to(out, X.shape)
    delta = np.clip(out - X, -EPSILON, EPSILON)
    return np.clip(X + delta, 0, 1).astype(np.float32)


def main(pop_size=POP, gens=GENS, target="baseline"):
    set_seed(); random.seed(SEED)
    info = load_step1()
    Xe, Ye = get_images("val", info["gp_evolve_val_indices"])
    Xt, Yt = get_images("test", info["attack_test_indices"])
    model = load_target(target)
    qc = QueryCounter(model)
    clean_ok = clean_correct(model, Xt, Yt)
    pset = build_pset()

    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMax)
    tb = base.Toolbox()
    tb.register("expr", gp.genHalfAndHalf, pset=pset, min_=1, max_=3)
    tb.register("individual", tools.initIterate, creator.Individual, tb.expr)
    tb.register("population", tools.initRepeat, list, tb.individual)
    tb.register("compile", gp.compile, pset=pset)

    def evaluate(ind):
        adv = apply_program(tb.compile(ind), Xe)
        m = margin(qc.probs(adv), Ye)
        success = (m < 0).mean()
        near = np.minimum(0, -m).mean()
        return (success + W_NEAR * near - W_SIZE * len(ind),)

    tb.register("evaluate", evaluate)
    tb.register("select", tools.selTournament, tournsize=TOURN_K)
    tb.register("mate", gp.cxOnePoint)
    tb.register("expr_mut", gp.genFull, min_=0, max_=2)
    tb.register("mutate", gp.mutUniform, expr=tb.expr_mut, pset=pset)
    for op in ("mate", "mutate"):
        tb.decorate(op, gp.staticLimit(key=operator.attrgetter("height"), max_value=MAX_HEIGHT))

    stats = tools.Statistics(lambda i: i.fitness.values[0])
    stats.register("max", np.max); stats.register("avg", np.mean)
    hof = tools.HallOfFame(1)
    t0 = time.time()
    pop, log = algorithms.eaSimple(tb.population(pop_size), tb, P_CX, P_MUT, gens,
                                   stats=stats, halloffame=hof, verbose=True)
    evo_time, evo_queries = time.time() - t0, qc.queries
    best = hof[0]
    func = tb.compile(best)

    def eval_set(X, Y):
        adv = apply_program(func, X)
        ok = margin(qc.probs(adv), Y) < 0
        return adv, ok

    _, ok_e = eval_set(Xe, Ye)
    q_before = qc.queries
    adv_t, ok_t = eval_set(Xt, Yt)
    test_queries = qc.queries - q_before
    linf, l2 = norms(adv_t - Xt)

    summary = {
        "target": target, "target_clean_acc_100": float(clean_ok.mean()),
        "attack_success_rate_on_clean_correct": float(ok_t[clean_ok].mean()),
        "adv_accuracy": float(1 - ok_t.mean()),
        "params": dict(pop=pop_size, gens=gens, p_cx=P_CX, p_mut=P_MUT, tournament_k=TOURN_K,
                       max_height=MAX_HEIGHT, w_near=W_NEAR, w_size=W_SIZE),
        "best_program": str(best), "program_size": len(best), "program_height": best.height,
        "evolve_success_rate_val50": float(ok_e.mean()),
        "test_attack_success_rate": float(ok_t.mean()),
        "baseline_adv_accuracy_gp": float(1 - ok_t.mean()),
        "test_linf_mean": float(linf.mean()), "test_l2_mean": float(l2.mean()),
        "evolution_queries": int(evo_queries), "evolution_time_s": evo_time,
        "test_queries_per_image": test_queries / len(Xt),
    }
    print(json.dumps(summary, indent=2))
    json.dump(summary, open(RESULTS_DIR / f"step3_gp{suffix(target)}.json", "w"), indent=2)
    json.dump([dict(gen=r["gen"], nevals=r["nevals"], max=float(r["max"]), avg=float(r["avg"]))
               for r in log], open(RESULTS_DIR / f"gp_log{suffix(target)}.json", "w"), indent=2)
    np.savez_compressed(RESULTS_DIR / f"gp_adv{suffix(target)}.npz", indices=np.array(info["attack_test_indices"]),
                        x=Xt, y=Yt, adv=adv_t, success=ok_t)


if __name__ == "__main__":
    import sys
    # usage: python gp_attack.py [pop gens] [baseline|soft|hard|stack]
    nums = [int(a) for a in sys.argv[1:] if a.isdigit()]
    tgt = [a for a in sys.argv[1:] if not a.isdigit()]
    main(*nums, target=tgt[0] if tgt else "baseline")
