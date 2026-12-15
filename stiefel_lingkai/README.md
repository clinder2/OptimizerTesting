# Quadratic dynamics: Muon and StiefelAdam

See [rotation experiments](ROTATIONS.md) for paired comparisons with rotated targets.
See [second-moment dynamics](MOMENT_ROTATION.md) for controlled angle sweeps and loss correlations.

## Preliminary result

Three paired seeds, 100 x 100 matrices, 1,000 steps. Values are medians, with final-loss ranges in parentheses. These are exploratory runs with transferred hyperparameters, not a per-spectrum tuning study.

| Singular values of A | Hessian condition number | Optimizer | Loss at 100 | Loss at 500 | Loss at 1,000 (range) | Final orthogonality error | Final distance to I |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 to 1 | 1 | Muon | 3.48 | 4.42e-7 | 1.48e-7 (1.35e-7 to 1.54e-7) | 5.52e-4 | 3.85e-4 |
| 1 to 1 | 1 | StiefelAdam | 0.0611 | 1.78e-3 | 3.45e-11 (3.39e-11 to 3.49e-11) | 8.43e-7 | 5.92e-6 |
| 1 to 10 | 100 | Muon | 90.9 | 2.77e-5 | 3.54e-6 (3.15e-6 to 3.58e-6) | 6.24e-4 | 4.41e-4 |
| 1 to 10 | 100 | StiefelAdam | 8.35 | 0.215 | 5.15e-9 (3.90e-9 to 9.16e-9) | 8.68e-7 | 9.13e-6 |
| 1 to 0.001 | 1e6 | Muon | 0.335 | 1.77e-6 | 1.41e-6 (1.29e-6 to 1.43e-6) | 1.35 | 1.01 |
| 1 to 0.001 | 1e6 | StiefelAdam | 0.0257 | 1.94e-3 | 4.55e-4 (4.17e-4 to 4.82e-4) | 1.88e-6 | 6.61 |

Orthogonality error is $\|W^TW-I\|_F$. On the ill-conditioned case, the median final singular-value range of $W$ is approximately [0.630, 1.200] for Muon and [0.9999995, 1.0000005] for StiefelAdam. The median squared error in the smallest-curvature eigenvector is 0.253 versus 1.72, respectively. In the largest-curvature eigenvector it is 2.79e-10 versus 4.65e-12. Thus both remove error in the stiffest direction, but under these schedules the position-constrained method retains considerably more error in a weak direction. The low loss does not imply $W$ is close to $I$ in the ill-conditioned case.

The rankings change during a run: StiefelAdam is ahead at step 100 in all three cases, Muon is ahead at step 500, and StiefelAdam is ahead again at step 1,000 in the first two. Muon's decay reaches its minimum at step 500, while StiefelAdam decays through step 1,000. These schedule differences are a major confounder, as are Muon's variance reduction, cautious weight decay and bfloat16 polar approximation versus StiefelAdam's adaptive tangent dynamics. The comparison does **not** isolate the causal effect of position versus momentum constraints.

For the ill-conditioned runs, median cumulative first-order gain and curvature penalty are 143.0 and 128.8 for Muon, versus 22.4 and 8.16 for StiefelAdam. The median across seeds of the per-step mean gradient/update cosine is 0.388 versus 0.675. These are descriptive statistics for the actual updates, not controlled causal explanations.

![Loss, gradients, orthogonality and Hessian-mode error trajectories](results/preliminary/dynamics.png)

![Initial and final gradient and weight singular-value spectra](results/preliminary/spectra.png)

![Update alignment and cumulative first-order and curvature terms](results/preliminary/update_dynamics.png)

## Setup and interpretation

The existing `MatrixSimple` objective is $L(W)=\|AW-A\|_F^2$, with minimizer $I$ and Hessian $H[Z]=2A^TAZ$. Each seed generates the same $A$ and initial $W$ for both optimizers. We use the existing log-spaced singular-value generator and orthogonal initialization, flipping one column when necessary to start in the positive-determinant component containing $I$. The original tuning code does not perform that determinant correction, another difference from the saved sweep.

The dominant Hessian eigenvalue is fixed by the objective, not a time-varying optimizer statistic: its median is approximately 2, 200, and 2, respectively, in the three rows above. Hessian condition numbers are approximately the squared condition numbers of $A$. The second and third cases also differ in absolute curvature scale, so they do not isolate condition number alone. Hessian eigenvalues are computed in float64 from $A^TA$ formed in float32; the smallest eigenvalues of the ill-conditioned case are near the precision limit. The top and bottom mode energies are $\|u^T(W-I)\|_2^2$ for the eigenvectors of $A^TA$. For the flat spectrum the Hessian is degenerate, so those individual directions are arbitrary and should not be interpreted as distinguished modes. Gradient and weight spectra are singular values, not eigenvalues; gradient spectra use the model's analytical gradient.

With $Z=W_t-W_{t+1}$, the exact quadratic identity is $L(W_t)-L(W_{t+1})=\langle G_t,Z\rangle-\langle Z,A^TAZ\rangle$. Per-step first-order, curvature, actual decrease, and update-gradient cosine are stored at every step. Loss and spectral diagnostics include step 0 and the actual final post-update state, sampled every 10 steps. Curves show seed medians and interquartile ranges; spectral lines show median singular values by rank. The largest observed absolute decomposition residual across all steps was 5.8e-4 on losses initially around 4,000, consistent with float32 rounding; the small smoke test and automated test check the identity directly.

## Reproduce

From the repository root, with the project dependencies installed and the external [Variational Stiefel Optimizer](https://github.com/konglk1203/VariationalStiefelOptimizer) checkout available:

```bash
export VAR_STIEFEL_PATH="$HOME/Desktop/VariationalStiefelOptimizer"
python3 stiefel_lingkai/compare_quadratic.py
python3 -m unittest stiefel_lingkai.test_compare_quadratic -v
```

The local adapter defaults to that external path; `stiefel_lingkai` itself does not contain the imported implementation. The experiment used external repository commit `dc2e7f76ba011ce08a475abdc826b69a0ce74e49`; its optimizer and utility files were unmodified, with SHA-256 hashes `d65d4fcec1dc5e971765e00871ca66401bd8c38282debb4d97ba316db9fa97ad` and `66b2e6bb706db5ded9bd79886440a0f9b9bb3ddd35ae2b2bdae26f3b314dfe8c`, respectively. The run used PyTorch 2.5.1, float32 CPU tensors, one CPU thread and the adapter's default StiefelAdam ForwardEuler, canonical metric, epsilon 1e-5, and 10 inner iterations. Muon internally uses bfloat16 for its polar approximation. Timing in the archives includes diagnostics and is not an optimizer benchmark.

The runner reads the existing `MuonvSteifelAdamV1_Quad_(n=100)` JSON records under `common/results/data/optimalHyperParams`. They describe the best saved single-seed sweep on $A$ singular values 1 to 10: Muon learning rate 0.3, momentum 0.9, beta2 0.95, weight decay 0.0001, warmup 0.1 and decay 0.5; StiefelAdam learning rate 0.03, betas (0.9, 0.95), warmup 0.05 and decay 1. Both use minimum learning rate 6e-5. Warmup and decay are fractions of the requested run length using the existing cosine schedule. The recorded `max_iters=999` is sweep output metadata; this experiment explicitly executes 1,000 updates. These settings are reused unchanged across spectra, and the seeds include the tuning seed 2.

Use `--help` for dimension, steps, seed, spectrum, sampling and output options. `--spectra START END` may be repeated and specifies base-10 exponents of the endpoint singular values. The saved [summary](results/preliminary/summary.json) contains run settings, hyperparameters and final median/min/max statistics; compressed per-seed arrays in the same directory retain all trajectories and spectra. Running again into the same output directory overwrites matching files.

Useful follow-up experiments are independently tuned, held-out-seed sweeps per spectrum, matched decay schedules, scale-matched Hessians, and ablations of Muon's variance reduction and weight decay. More seeds and higher-precision target construction would be needed to strengthen the conclusions, particularly near the smallest eigenvalue.