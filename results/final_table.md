# Final results (100 fixed test images, L-inf budget EPS = 0.1)

## Accuracy
| Model | Clean acc (10k test) | Adv. acc - GA (direct) | Adv. acc - GP (direct) | Adv. acc - GA (transfer from baseline) | Adv. acc - GP (transfer from baseline) |
|---|---|---|---|---|---|
| Baseline CNN | 90.8% | 16% | 63% | 16% | 63% |
| Ensemble (soft vote) | 91.5% | 33% | 92% | 92% | 88% |
| Ensemble (hard vote) | 91.4% | 72% | 89% | 92% | 89% |
| Ensemble (stacking) | 92.2% | 28% | 91% | 90% | 91% |

## Attacks crafted directly against each model
| Target | GA success | GA median queries to 1st success | GA mean queries | GA L-inf / L2 | GP success | GP evolution queries | GP L-inf / L2 | Best GP program |
|---|---|---|---|---|---|---|---|---|
| Baseline CNN | 84% | 120 | 1891 | 0.10 / 1.87 | 37% | 119,150 (+1 per image) | 0.10 / 2.79 | `invert(contrast(contrast(X, 0.9), 0.9))` |
| Ensemble (soft vote) | 66% | 288 | 2713 | 0.10 / 1.92 | 6% | 120,350 (+1 per image) | 0.10 / 2.76 | `invert(add(edges(X), X))` |
| Ensemble (hard vote) | 26% | 48 | 3535 | 0.10 / 1.86 | 9% | 119,050 (+1 per image) | 0.10 / 2.79 | `invert(sharpen(add(add(X, X), X)))` |
| Ensemble (stacking) | 72% | 192 | 2599 | 0.10 / 1.90 | 9% | 119,600 (+1 per image) | 0.10 / 2.62 | `blur(contrast(blur(img_max(X, contrast(edges(X), -0.95))), -0.36))` |

Success rate = fraction of images the target classified correctly when clean that the attack turned into a misclassification. Adversarial accuracy = accuracy on all 100 attacked images.
