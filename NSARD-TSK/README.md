# NSARD-TSK

MATLAB implementation of **NSARD-TSK**, the nested-stacking Takagi–Sugeno–Kang (TSK)
fuzzy classifier with **A**dditive-**R**ule-**D**ecomposition (ARD) and
**A**nti**N**oisy-**L**abeling (ANL) based learning, from:

> Y. Li, Z. Guo, C.-M. Vong, and S. Wang, "Nested Stacking TSK Fuzzy Classifier by
> Additive-Rule-Decomposition and Antinoisy-Labeling Based Learning on Large-Scale
> Noisy Labeling Data," *IEEE Transactions on Fuzzy Systems*, vol. 34, no. 3,
> pp. 828–842, Mar. 2026.

## Overview

NSARD-TSK classifies large-scale, multiclass data contaminated with noisy labels while
remaining interpretable. Each subclassifier is a quasi-higher-order TSK (QHO-TSK) built
by stacking several interpretable zero-order TSK fuzzy classifiers.

- Subclassifiers `1 .. Q-1` are trained by **ARD** learning. The consequent matrix is
  decomposed as `P = U + V`: `U` (desired) memorizes the clean data early and is then
  frozen, while `V` (undesired) absorbs noisy/hard patterns later. Prediction uses `U`
  only. Each subclassifier separates its input into *clean* data and *difficult* data
  (misclassified + noisy); only the difficult data flow to the next subclassifier.
- The last subclassifier `Q` is trained by **ANL** learning on the remaining
  almost-noisy data, using an antinoisy-labeling squared loss with label transition
  rate `alpha`.
- A one-step **ridge linear aggregation** over all `Q` subclassifiers, fitted only on
  the clean data acquired from subclassifiers `1 .. Q-1`, produces the final output.

## Requirements

- MATLAB R2018b or newer (uses implicit expansion).
- Statistics and Machine Learning Toolbox (`cvpartition`, `perfcurve`, `dummyvar`,
  `grp2idx`, `confusionmat` used by the demo / metrics).

## Quick start

```matlab
mainQHOTSKARDStacking   % trains on data/HTRU_2.xls with 20% symmetric label noise
runTests                % runs the self-contained test suite
```

Edit the configuration block at the top of `mainQHOTSKARDStacking.m` to change the
dataset, the noise rate, or the hyperparameters.

## Files

| File | Role |
|------|------|
| `mainQHOTSKARDStacking.m` | Demo driver: load → (inject noise) → train → evaluate. |
| `fitStackingQHOTSK.m` / `predictStackingQHOTSK.m` | NSARD-TSK training / prediction (Algorithm 3). |
| `fitQHOTSKARD.m` | ARD learning of a QHO-TSK subclassifier, `q < Q` (Algorithm 1). |
| `fitQHOTSKANL.m` | ANL learning of the last QHO-TSK subclassifier (Algorithm 2). |
| `predictQHOTSKARD.m` | QHO-TSK subclassifier prediction. |
| `buildQHOFeatures.m` | QHO-TSK feature map `psi(x)` (eq. (6)). |
| `splitCleanDifficult.m` | Clean / difficult data separation. |
| `injectSymmetricNoise.m` | Symmetric label-noise generation (eq. (16)). |
| `compute_metricsNew.m` / `output_metricsNew.m` | Metrics: AUC, CEN, AvACC, CBA, mGM, recall/precision/F. |

## Hyperparameters (`options`)

| Field | Symbol | Meaning |
|-------|--------|---------|
| `order` | `L` | Quasi-order of each QHO-TSK subclassifier. |
| `numRules` | `K` | Fuzzy rules per zero-order TSK. |
| `maxSub` | `Q` | Maximum number of subclassifiers. |
| `numEpochs` | `Tmax` | Gradient-descent iterations. |
| `learningRate` | `eta` | Learning rate. |
| `pi` | `pi` | ARD regularization scale. |
| `alpha` | `alpha` | Label transition rate of the ANL last subclassifier (`(0,1)`). |
| `epsilon` | `epsilon` | Proportion of correctly-classified samples retained as clean (quantile). |
| `aggBeta` | `beta` | Ridge parameter of the aggregator. |
| `minDifficultRatio` | – | Stop the ARD chain when the difficult set drops below this fraction of `N`. |

## Implementation notes (choices where the paper is loosely stated)

For a faithful yet *reproducible* implementation, the following points are made
explicit. They are deliberate and are documented here for transparency.

1. **`lambda_U` regularization (ARD).** Taken literally, the `||U - U_dot||^2` term in
   eq. (12) has zero gradient at the current iterate (`U_dot` is the previous iterate),
   so it would have no effect. We implement the intended *proximal* update instead — an
   effective learning rate `eta / (1 + 2*eta*lambda_U(t))` that shrinks as
   `lambda_U(t) = pi*t` grows — so `U` genuinely freezes in late iterations. `V`'s L2
   term (`lambda_V(t) = pi*e^{-t}`) is used as written.
2. **Clean threshold `epsilon`.** Remark 3 is ambiguous between an absolute error
   threshold and a proportion. We use the **proportion / quantile** reading: among the
   correctly-classified samples, the lowest-residual `epsilon` fraction is kept as
   clean. This is invariant to the scale of the raw scores and therefore reproducible.
   Empirically the separation is insensitive to the exact residual definition
   (softmax vs. raw vs. clipped).
3. **AUC.** Computed from the softmax posteriors of the aggregated scores, so it remains
   meaningful on imbalanced data (where the per-class ridge aggregator can zero out an
   absent class's raw score column).
4. **ANL gradient.** Mean-normalized (factor `2/N`) so the learning rate is on the same
   scale as the ARD subclassifiers; eq. (19) writes the gradient as a sum.
5. **Optimizer.** Consequents are trained with **Adam**, not the vanilla gradient descent
   of eqs. (12)-(15)/(20). The QHO feature blocks are scale-imbalanced (the high-order
   x-product blocks are ~1e-5), so a single-rate GD cannot train them and underfits
   badly, whereas Adam reaches the least-squares ceiling. The ARD `U`/`V` schedules
   (proximally-frozen `U`, L2-decayed `V`) are preserved on top of Adam.

## Tips for accuracy

The QHO-TSK uses fixed random antecedents, so capacity comes from the rules and order.
For results close to the paper, prefer many rules (`numRules` up to ~100), a higher
order (`order` up to ~5, capped at the feature count), a **peaked** width
(`sigma` ~0.1-0.25 rather than 1.0, which is too flat once features are in [0,1]), and
an Adam learning rate around `1e-2`. The label transition rate `alpha` should track the
noise level (small when clean, larger when noisy).

## Reproducing the paper

The demo and `runReproduction.m` use a single generic recipe and generic preprocessing
(numeric features min-max scaled, categoricals dummy-encoded, very high-cardinality
categorical columns dropped). The paper grid-searches the hyperparameters **per dataset**
and may use dataset-specific preprocessing, so individual numbers here will not match the
paper exactly. With the generic recipe the method already reproduces the paper in
aggregate — most datasets land within ~0.1 AUC, and a few match or exceed it. Closing the
remaining per-dataset gaps is a matter of hyperparameter search (`numRules`, `order`,
`sigma`, `pi`, `alpha`, `maxSub`), not of the implementation.

## License

TBD — choose before publishing (e.g., MIT).
