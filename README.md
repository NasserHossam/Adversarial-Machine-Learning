# Adversarial Attacks and Robustness Evaluation (Project A)

Black-box adversarial attacks on a Fashion-MNIST classifier using a Genetic Algorithm (GA)
and Genetic Programming (GP), and an ensemble of classifiers as a defence.
L-infinity budget EPS = 0.1, seed 42, CPU only.

**Report:** [REPORT.md](REPORT.md) (also as Word: [REPORT.docx](REPORT.docx), rebuilt with `python tools/build_report_docx.py`).

| Result (100 fixed test images) | Baseline CNN | Soft-vote ensemble |
|---|---|---|
| Clean test accuracy (10k) | 90.8% | 91.5% |
| GA attack success | 84% | 66% |
| GP attack success | 37% | 6% |

## Setup
```
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```
Fashion-MNIST downloads automatically to `~/datasets` (override with the `FMNIST_DATA_DIR` environment variable).

## Run (from the `src` folder, in order)
| Command | Step | Approx. CPU time |
|---|---|---|
| `python train_baseline.py` | 1. Train baseline CNN, fix the 100 attack images | 8 min |
| `python ga_attack.py` | 2. GA attack on the baseline | 1-2 min |
| `python plot_ga.py` | 2. GA figures | seconds |
| `python gp_attack.py` | 3. GP attack on the baseline | 1 min |
| `python plot_gp.py` | 3. GP figures | seconds |
| `python train_ensemble.py` | 4. Train ensemble members and stacking combiner | 30 min |
| `python eval_ensemble.py` | 4. Transfer evaluation | 1 min |
| `python ga_attack.py soft` (also `hard`, `stack`) | 5. GA directly against an ensemble | 15-25 min each |
| `python gp_attack.py soft` (also `hard`, `stack`) | 5. GP directly against an ensemble | 3-4 min each |
| `python final_report.py` | 5. Final tables and figures | seconds |

## Layout
- `src/config.py` - shared settings (EPS, seeds, sample counts)
- `src/data.py` - 50k/10k/10k train/validation/test split
- `src/models.py`, `src/ensemble.py` - classifiers and the ensemble (soft, hard, stack)
- `src/common.py` - query counting, margin, norms, target loading
- `results/` - JSON metrics, adversarial images (`.npz`), `final_table.md`
- `figures/` - all plots
- `models/` - trained weights
