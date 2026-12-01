# Adversarial Attacks and Robustness Evaluation of Machine Learning Models

**Individual Project — Project A: Adversarial Machine Learning**
Author: Nasser Hossam · November 2026

## Abstract

Under a black-box L∞ budget of ε = 0.1, a Genetic Algorithm (GA) fooled a Fashion-MNIST CNN on 84% of 100 fixed test images. An ensemble of four diverse models cut the GA's success to 26–72%, depending on how the members are combined.

The baseline CNN reaches 90.8% clean test accuracy. The GA evolves a per-image perturbation and needs a median of 120 model queries. Genetic Programming (GP) evolves one reusable image-transformation program instead. Its best program, `invert(contrast(contrast(X, 0.9), 0.9))`, fools the baseline on 37% of unseen test images at one query per image.

The ensemble combines a baseline CNN, a wider CNN, an MLP and a noise-trained CNN by soft voting, hard voting or stacking. It improves clean accuracy (up to 92.2%) and resists both attacks better. Attacks transferred from the baseline barely affect it (88–92% accuracy). Attacks crafted directly against it still succeed, which shows that robustness must be measured with adaptive attacks.

## 1. Introduction and objectives

Adversarial examples are inputs changed by a small, deliberate amount so that a classifier predicts the wrong class [2, 3]. This project builds evolutionary attacks that create such examples and tests whether ensemble learning makes a classifier harder to fool.

**Threat model.** All attacks are black-box: they only query the model's output probabilities and never use gradients or weights. Each adversarial image must stay within an L∞ distance of ε = 0.1 of the original (pixels in [0, 1]). The target model is frozen during every attack.

**Project structure.** The work follows the five required parts:

1. Dataset and a baseline classifier, with a fixed set of test images for all attacks.
2. A GA that evolves a perturbation for each image.
3. A GP that evolves a reusable image-transformation program.
4. An ensemble of diverse classifiers with three combination strategies.
5. A fair comparison of all attacks against the baseline and the ensembles.

**Evaluation metrics.** Clean accuracy, adversarial accuracy and attack success rate. Perturbation size is reported as L∞ and L2 norms, and cost as the number of model queries and runtime.

## 2. Dataset and baseline classifier (Part 1)

The baseline CNN reaches **90.8% accuracy on the 10,000 held-out test images** of Fashion-MNIST.

**Dataset choice.** Fashion-MNIST [1] has 70,000 grayscale 28×28 images of 10 clothing classes. It suits this project for four reasons:

- It is a public, standard, labelled image-classification benchmark, so results can be compared and repeated.
- It is harder than MNIST: classes such as Shirt, T-shirt, Pullover and Coat look alike, so attacks are meaningful.
- It is small enough to train several models and run thousands of attack queries on a CPU-only laptop.
- Pixels lie in [0, 1], so an L∞ budget of ε = 0.1 has a clear meaning (10% of the intensity range).

**Data split (seed 42).**

| Split | Images | Used for |
| --- | --- | --- |
| Train | 50,000 | Training all classifiers |
| Validation | 10,000 | Model checks, stacking combiner, GP evolution images |
| Test | 10,000 | Final evaluation and all attack images only |

**Baseline model.** A small CNN: two 3×3 convolution layers (32 and 64 filters) with ReLU and max pooling, a 128-unit dense layer with dropout 0.3, and a 10-class output. It was trained for 8 epochs with Adam (learning rate 0.001, batch size 128) and reached 91.7% validation accuracy.

**Fixed attack set.** 100 test images that the baseline classifies correctly were drawn at random (seed 42). Every attack and every model is evaluated on these same 100 images. GP evolution uses 50 separate, correctly classified validation images, so the test images stay unseen during evolution.

## 3. Genetic Algorithm attack (Part 2)

The GA fooled the baseline on **84 of the 100 test images**, with a median of 120 queries to the first success. Random sign noise with the same 5,000-query budget fooled it on only 38.

**Chromosome.** A 14×14 grid of 196 real-valued genes, each in [−ε, ε]. Each gene is stretched over a 2×2 pixel block to form the 28×28 perturbation δ. The ε limit therefore holds by construction. The adversarial image is clip(x + δ, 0, 1).

**Fitness (minimised).** With margin m = p(true class) − max p(other class), where m < 0 means misclassified:

$$f(\delta) = \max(m, -\kappa) + \lambda \cdot \frac{\Vert\delta\Vert_2}{\Vert\varepsilon\mathbf{1}\Vert_2}, \quad \kappa = 0.05, \; \lambda = 0.1$$

Before success, the margin term dominates and pushes towards misclassification. Once the margin passes −κ, that term is capped, so evolution can only improve fitness by shrinking the perturbation.

**Operators and settings.**

| Component | Choice | Justification |
| --- | --- | --- |
| Initialisation | Each gene randomly +ε or −ε | Under an L∞ limit the strongest perturbations lie at the corners of the ε-box |
| Selection | Tournament (k = 3) + 2 elites | Moderate pressure keeps diversity; elitism never loses the best solution |
| Crossover | Uniform, probability 0.7 | Genes are independent pixel blocks, so mixing them freely combines useful regions |
| Mutation | Gaussian (σ = ε/2), per gene with probability 0.05, then clipped | Small local changes; clipping keeps the ε limit |
| Budget | Population 50, up to 100 generations (5,000 queries) | Stops 20 generations after the first success to refine |

**Design iteration.** A first version used one gene per pixel (784 genes) with uniform random starting values. On 10 trial images it reached only 50% success, against 40% for random noise. Switching to the 14×14 chromosome and corner initialisation raised success to 80% on the same images. The smaller search space and stronger start make black-box search far more efficient.

**Results against the baseline (100 images).**

| Metric | GA | Random noise |
| --- | --- | --- |
| Attack success rate | 84% | 38% |
| Queries to first success | Median 120, mean 377 | — |
| Total queries per image | Mean 1,891 | Mean 3,179 |
| Mean L∞ / L2 of successful perturbations | 0.10 / 1.87 | — |
| Runtime for 100 images | 73 s | — |

Most images are cracked within about 10 generations; a few never are. The refinement phase reduces the perturbation only slightly (L2 1.87 against a maximum of 2.80).

![GA adversarial examples against the baseline](figures/ga_examples.png)

*Figure 1. GA attacks on the baseline: originals (top), adversarial images with the new prediction (middle) and the perturbation (bottom, red = brighter, blue = darker).*

![GA convergence](figures/ga_convergence.png)

*Figure 2. Best fitness per generation for 20 images (blue) and the mean over all 100 (red).*

## 4. Genetic Programming attack (Part 3)

The best evolved program fools the baseline on **37% of the 100 unseen test images**, using a single query per image.

**Representation.** A strongly typed expression tree (DEAP [11]) maps a batch of images to images. Any program P is applied to an input x and projected into the same budget as the GA:

$$x_{adv} = \mathrm{clip}\left(x + \mathrm{clip}(P(x) - x, -\varepsilon, \varepsilon), 0, 1\right)$$

**Terminals.** The input image X, and random float constants in [−1, 1].

**Function set (14 image operations).**

| Function | Operation |
| --- | --- |
| blur(I) | 3×3 mean filter |
| sharpen(I) | I + (I − blur(I)) |
| edges(I) | Gradient magnitude, \|dx\| + \|dy\| |
| shift_right(I), shift_down(I) | Roll the image by one pixel |
| invert(I) | 1 − I |
| add(I, J), sub(I, J) | Pixel-wise sum and difference |
| img_max(I, J), img_min(I, J) | Pixel-wise maximum and minimum |
| scale(I, c) | c · I |
| brighten(I, c) | I + c |
| contrast(I, c) | (I − mean) · (1 + c) + mean |
| checker(I, c) | I + c · checkerboard pattern |

**Fitness (maximised)** on the 50 evolution images from the validation split:

$$F(P) = \mathrm{success\ rate} + 0.1 \cdot \mathrm{near\ miss} - 0.002 \cdot \mathrm{size}(P)$$

The near-miss term, the mean of min(0, −margin), rewards programs that come close to fooling the model. It gives the search a gradient before any image is fooled. The size term (node count) and a maximum tree height of 8 control bloat.

**Evolution settings.** Population 100, 30 generations, tournament selection (k = 3), one-point subtree crossover (0.7), uniform subtree mutation (0.2), and a hall of fame that keeps the best program.

**Best program.**

```
invert(contrast(contrast(X, 0.9), 0.9))
```

The two contrast steps stretch the contrast by about 1.9² ≈ 3.6, and invert flips the result. After projection to ±ε, every dark background pixel becomes 0.1 brighter and every bright pixel of the item becomes 0.1 darker. The program is therefore a universal contrast-reduction attack. It mostly turns shoes into Bag and tops into Shirt.

**Generalisation.** Success is 34% on the 50 evolution images and 37% on the 100 unseen test images, so the program generalises rather than overfits. Evolution cost 119,150 queries and 43 s once; applying the program costs one query per image. Its perturbations use almost the whole budget (mean L2 2.78, against 1.87 for the GA).

![Best GP program on unseen test images](figures/gp_examples.png)

*Figure 3. The best GP program on unseen test images. The difference row shows the rule: background +ε (red), item −ε (blue).*

**Implementation note.** An early trial found no successful program. The cause was a bug: the margin function indexed probabilities incorrectly when given a batch of labels. The GA was unaffected because it passes one label at a time. After the fix, single operations already fooled the model on up to 28% of images.

## 5. Ensemble learning for robustness (Part 4)

All three ensembles are more accurate on clean images than the baseline, and stacking is the best at 92.2%.

**Members.** Diversity comes from architecture, inputs seen and training data, so the members are unlikely to fail on the same images.

| Member | Architecture and training | Clean test accuracy (10k) |
| --- | --- | --- |
| baseline | Step 1 CNN (the attack target) | 90.8% |
| wide_cnn | 5×5 filters, batch normalisation, wider layers (48/96 filters, 256 units), 8 epochs | 91.7% |
| mlp | Fully connected 784–512–256–10, no convolutions, 15 epochs | 88.6% |
| noisy_cnn | Baseline architecture trained with random ±ε sign noise added to inputs, 8 epochs | 87.5% |

Each member was trained with a different random seed.

**Combination strategies.**

- **Soft voting:** average the members' class probabilities and predict the largest. It uses each model's confidence.
- **Hard voting:** each member votes for its predicted class and the majority wins; ties are broken by summed probability. It limits the influence of one confidently wrong member.
- **Stacking:** a logistic regression takes the 4 × 10 member probabilities as input. It is trained on the validation split only, so it never sees test data.

| Ensemble | Clean test accuracy (10k) |
| --- | --- |
| Soft voting | 91.5% |
| Hard voting | 91.4% |
| Stacking | 92.2% |

The robustness of these ensembles against the GA and GP attacks, both transferred and crafted directly, is evaluated in the next section.

## 6. Performance evaluation (Part 5)

Ensembles lower the GA's success from 84% to between 26% and 72%, and the GP's from 37% to under 10%. No ensemble stops the GA when it attacks the ensemble directly.

Two settings are compared on the same 100 test images:

- **Transfer:** the adversarial images crafted against the baseline in Parts 2–3 are fed to each ensemble.
- **Direct (adaptive):** the GA is rerun and the GP is re-evolved with the ensemble itself as the target, using identical settings.

**Adversarial accuracy** (accuracy on the 100 attacked images; higher means more robust).

| Model | Clean, 100 images | GA direct | GP direct | GA transferred | GP transferred |
| --- | --- | --- | --- | --- | --- |
| Baseline CNN | 100% | 16% | 63% | 16% | 63% |
| Soft voting | 98% | 33% | 92% | 92% | 88% |
| Hard voting | 97% | 72% | 89% | 92% | 89% |
| Stacking | 100% | 28% | 91% | 90% | 91% |

**Attacks crafted directly against each model.** Success rate counts only images the target classified correctly when clean.

| Target | GA success | GA median queries to first success | GA mean queries per image | GA L∞ / L2 | GP success | GP evolution queries | GP L∞ / L2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline CNN | 84% | 120 | 1,891 | 0.10 / 1.87 | 37% | 119,150 | 0.10 / 2.79 |
| Soft voting | 66% | 288 | 2,713 | 0.10 / 1.92 | 6% | 120,350 | 0.10 / 2.76 |
| Hard voting | 26% | 48 | 3,535 | 0.10 / 1.86 | 9% | 119,050 | 0.10 / 2.79 |
| Stacking | 72% | 192 | 2,599 | 0.10 / 1.90 | 9% | 119,600 | 0.10 / 2.62 |

After evolution, each GP program costs one query per attacked image. The best programs evolved against the ensembles were `invert(add(edges(X), X))` (soft), `invert(sharpen(add(add(X, X), X)))` (hard) and `blur(contrast(blur(img_max(X, contrast(edges(X), -0.95))), -0.36))` (stacking). All three again reduce contrast. Against every ensemble, GP success on the evolution images fell from 34% to 12%.

![Attacks crafted directly against the soft-voting ensemble](figures/ensemble_examples.png)

*Figure 4. Attacks crafted directly against the soft-voting ensemble: the GA's per-image noise and the GP's contrast-reduction rule.*

**Runtime.** On a CPU-only laptop, the GA took 73 s for 100 images against the baseline and about 14–20 minutes against an ensemble, since each query runs four models. One GP evolution took 43 s against the baseline and about 3–4 minutes against an ensemble.

## 7. Discussion and limitations

The ensemble improves robustness without costing clean accuracy, but only an attack crafted directly against it shows how much.

**Transfer results overstate robustness.** Images crafted against the baseline barely affect the ensembles (88–92% accuracy). The GA's perturbations are tuned to one model's decision boundary, and the other members outvote it. Attacked directly, the soft-voting ensemble falls to 33% accuracy. Both views are needed, in line with the transferability literature [7, 8].

**Hard voting looks most robust partly because it hides information.** A majority vote changes only in jumps, so most GA candidates score the same and selection gets almost no signal. Most images used nearly the full 5,000-query budget (mean 3,535). Images that did fall were cracked fast (median 48 queries), probably those where members already disagreed. This resembles gradient masking [9]: a stronger or score-free attack could do better.

**Stacking is the easiest ensemble for the GA (72% success).** Its logistic-regression combiner probably weights one or two members heavily, so it behaves more like a single model. Its smooth probabilities also give the GA a clear fitness signal.

**GA vs GP trade-off.**

| | GA | GP |
| --- | --- | --- |
| What it evolves | One perturbation per image | One program for all images |
| Strength vs baseline | 84% | 37% |
| Cost per attacked image | About 1,900–3,500 queries | 1 query (after about 120,000 once) |
| Perturbation size (L2) | About 1.9 | About 2.6–2.8 (near the maximum) |
| Interpretability | Low: pixel noise | High: a readable rule |

The GP's universal rule suffers most against the ensemble, because different members fail on different images and one simple rule cannot fool most of them at once.

**Limitations.**

- Results use one dataset, one ε and one seed; differences of a few points between ensembles may not be significant.
- 100 attack images give coarse rates (each image = 1 point).
- GA perturbations are visible on the black background as 2×2 blocks, and the refinement phase shrinks them only slightly.
- GP evolved on only 50 images with a population of 100; larger runs may find stronger programs.
- The ensemble contains the baseline itself, so transferred attacks always fool one of the four members.

## 8. Reproducibility

Every experiment uses seed 42 (ensemble members use seeds 43–45) and fixed library versions: Python 3.12, torch 2.15.0 (CPU), torchvision 0.29.2, DEAP 1.4.4, numpy 2.4.4, scikit-learn 1.8.0 and matplotlib 3.10.9. The data split, the 100 attack images and the 50 GP evolution images are saved to `results/step1_baseline.json` and reused by every step.

| Script | Step | Output |
| --- | --- | --- |
| `src/train_baseline.py` | Train the baseline, fix the attack set | `models/baseline_cnn.pt`, `results/step1_baseline.json` |
| `src/ga_attack.py [target]` | GA attack | `results/step2_ga*.json`, `results/ga_adv*.npz` |
| `src/gp_attack.py [target]` | GP attack | `results/step3_gp*.json`, `results/gp_adv*.npz` |
| `src/train_ensemble.py` | Train members and the stacking combiner | `models/*.pt`, `models/stacker.pkl` |
| `src/eval_ensemble.py` | Transfer evaluation | `results/step4_ensemble.json` |
| `src/final_report.py` | Final tables and figures | `results/final_table.md`, `figures/final_*.png` |

The target is `baseline` (default), `soft`, `hard` or `stack`. Shared settings (ε, seeds, sample counts) live in `src/config.py`. All runs were on a CPU-only Windows laptop. See `README.md` for setup and the order to run the scripts.

## 9. Conclusion

Evolutionary search is an effective black-box attack: the GA fooled a 90.8%-accurate CNN on 84% of test images within ε = 0.1, using about 120 queries in the typical case. GP found a readable, reusable rule ("reduce the contrast by ε") that fools the model on 37% of unseen images for one query each.

Ensembling four diverse models raised clean accuracy to 92.2% and made both attacks clearly weaker. It is not a complete defence: a GA aimed at the soft-voting or stacking ensemble still succeeds on two-thirds or more of the images. Robustness claims should therefore rest on adaptive attacks against the defended model, not on attacks transferred from another model.

## References

1. H. Xiao, K. Rasul, R. Vollgraf. Fashion-MNIST: a novel image dataset for benchmarking machine learning algorithms. 2017. [arXiv:1708.07747](https://arxiv.org/abs/1708.07747)
2. C. Szegedy et al. Intriguing properties of neural networks. ICLR 2014. [arXiv:1312.6199](https://arxiv.org/abs/1312.6199)
3. I. Goodfellow, J. Shlens, C. Szegedy. Explaining and harnessing adversarial examples. ICLR 2015. [arXiv:1412.6572](https://arxiv.org/abs/1412.6572)
4. M. Alzantot et al. GenAttack: practical black-box attacks with gradient-free optimization. GECCO 2019. [arXiv:1805.11090](https://arxiv.org/abs/1805.11090)
5. J. Su, D. V. Vargas, K. Sakurai. One pixel attack for fooling deep neural networks. IEEE TEVC 2019. [arXiv:1710.08864](https://arxiv.org/abs/1710.08864)
6. M. Andriushchenko et al. Square Attack: a query-efficient black-box adversarial attack via random search. ECCV 2020. [arXiv:1912.00049](https://arxiv.org/abs/1912.00049)
7. N. Papernot, P. McDaniel, I. Goodfellow. Transferability in machine learning: from phenomena to black-box attacks using adversarial samples. 2016. [arXiv:1605.07277](https://arxiv.org/abs/1605.07277)
8. F. Tramèr et al. Ensemble adversarial training: attacks and defenses. ICLR 2018. [arXiv:1705.07204](https://arxiv.org/abs/1705.07204)
9. A. Athalye, N. Carlini, D. Wagner. Obfuscated gradients give a false sense of security. ICML 2018. [arXiv:1802.00420](https://arxiv.org/abs/1802.00420)
10. J. R. Koza. Genetic Programming: On the Programming of Computers by Means of Natural Selection. MIT Press, 1992.
11. F.-A. Fortin, F.-M. De Rainville, M.-A. Gardner, M. Parizeau, C. Gagné. DEAP: evolutionary algorithms made easy. Journal of Machine Learning Research 13(70):2171–2175, 2012. [jmlr.org](https://jmlr.org/papers/v13/fortin12a.html)
12. A. Paszke et al. PyTorch: an imperative style, high-performance deep learning library. NeurIPS 2019. [arXiv:1912.01703](https://arxiv.org/abs/1912.01703)
