# Annealed Langevin Monte Carlo — non-log-concave sampling experiments

Small, self-contained NumPy experiments that accompany a course-project review
(ECE 273, UC San Diego) of

> W. Guo, M. Tao, Y. Chen.
> *Provable Benefit of Annealed Langevin Monte Carlo for Non-log-concave Sampling.*
> ICLR 2025. arXiv:2407.16936.

The paper proves that an **annealed** version of Langevin Monte Carlo (ALMC)
reaches `KL(pi || output) <= eps^2` in `O~(d beta^2 A^2 / eps^6)` oracle calls
**without** an isoperimetric (log-Sobolev) assumption, where `A` is the
*Wasserstein action* of an annealing curve. These scripts are small toy
illustrations of two of its messages. They are my own illustrations and are not
the experiments reported in the paper.

Everything is plain Python with **NumPy + Matplotlib only**, and runs in a few
seconds on a laptop with fixed random seeds.

## What's here

| Script | What it does | Output |
| --- | --- | --- |
| `sims/action_numerical.py` | Numerically integrates the action of the Gaussian-convolution annealing curve for a two-mode 1-D target, and compares it against an exponential barrier proxy. | `figures/action_vs_separation.pdf`, `figures/interpolation_curve.pdf` |
| `sims/almc_vs_lmc.py` | Runs exact ALMC vs. plain LMC on a 1-D double well, and fits how the number of oracle calls grows with the target accuracy. | `figures/almc_vs_lmc_double_well.pdf` |

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python sims/action_numerical.py      # writes figures/action_vs_separation.pdf, figures/interpolation_curve.pdf
python sims/almc_vs_lmc.py           # writes figures/almc_vs_lmc_double_well.pdf
```

Both scripts write their figures into `figures/`.

## Results

### 1. The action stays bounded while isoperimetry blows up

For the convolution annealing curve on a two-mode target, the action stays
bounded as the modes move apart, while an exponential barrier proxy (a stand-in
for the log-Sobolev constant) grows out of the top of the plot. This is the
regime where annealing helps: small action does **not** require a small
isoperimetric constant.

![action vs separation](figures/action_vs_separation.png)

The interpolation curve itself, deforming an easy regularized distribution into a
two-mode target:

![interpolation curve](figures/interpolation_curve.png)

### 2. ALMC vs. plain LMC on a double well

On a double well `V(x) = A0 (x^2 - 1)^2` with a barrier high enough to make plain
LMC metastable:

- **Left:** at a matched oracle budget, ALMC recovers both wells with roughly
  equal mass (`KL ≈ 0.18`), while plain LMC (started in the right well) keeps
  about 83% of its mass in the starting well and only ~17% in the far well
  (`KL ≈ 0.38`).
- **Right:** sweeping the budget and fitting `M ∝ eps^{-alpha}` gives a measured
  exponent `alpha ≈ 2.3`, well below the worst-case `eps^{-6}`. On this toy
  problem the worst-case rate looks pessimistic (interpret conservatively — it is
  one example, and the KL estimate is limited by the kernel-density resolution).

![ALMC vs LMC](figures/almc_vs_lmc_double_well.png)

## Notes

- KL is estimated as `KL(pi || nu_hat) = ∫ pi log(pi / nu_hat)` on a fine grid,
  with `nu_hat` a Gaussian kernel-density estimate of the sampler output — the
  same direction as the paper's guarantee.
- Random seeds are fixed, so re-running reproduces the figures.
- The coarsest budgets in the scaling sweep are numerically unstable (steps get
  large) and are excluded from the fit.

## License

MIT — see [`LICENSE`](LICENSE).
