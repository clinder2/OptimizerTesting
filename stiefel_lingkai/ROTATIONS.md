# Rotated quadratic targets

**Scope correction:** These results do not show that StiefelAdam is rotation invariant. They compare relatively large target rotations with fixed initial weights and only three seeds. For the attached small-angle, repeated-spectrum protocol, the adjacent-coordinate rotation used here would not rotate the eigenspaces of a diagonal target with eigenvalues `[1, 1, 0.001, 0.001]`. See the separate [coordinate probe](COORDINATE_PROBE.md).

## Preliminary results

The table gives median loss across seeds 0, 1, and 2 after 100, 500, and 1,000 updates. The $100\times100$ target uses log-spaced singular values. Angles are in radians.

| A singular values | Angle | Optimizer | Loss at 100 | Loss at 500 | Loss at 1,000 |
| --- | ---: | --- | ---: | ---: | ---: |
| 1 to 10 | 0 | Muon | 90.9 | 2.77e-5 | 3.54e-6 |
| 1 to 10 | 0 | StiefelAdam | 8.35 | 0.215 | 5.15e-9 |
| 1 to 10 | $\pi/8$ | Muon | 86.8 | 2.65e-5 | 3.64e-6 |
| 1 to 10 | $\pi/8$ | StiefelAdam | 1.54 | 0.136 | 5.42e-9 |
| 1 to 10 | $\pi/4$ | Muon | 96.6 | 2.61e-5 | 3.82e-6 |
| 1 to 10 | $\pi/4$ | StiefelAdam | 10.4 | 0.151 | 3.99e-9 |
| 1 to 0.001 | 0 | Muon | 0.335 | 1.77e-6 | 1.41e-6 |
| 1 to 0.001 | 0 | StiefelAdam | 0.0257 | 1.94e-3 | 4.55e-4 |
| 1 to 0.001 | $\pi/8$ | Muon | 0.356 | 1.77e-6 | 1.39e-6 |
| 1 to 0.001 | $\pi/8$ | StiefelAdam | 0.0251 | 2.97e-3 | 4.66e-4 |
| 1 to 0.001 | $\pi/4$ | Muon | 0.252 | 1.76e-6 | 1.40e-6 |
| 1 to 0.001 | $\pi/4$ | StiefelAdam | 0.0244 | 1.92e-3 | 4.36e-4 |

For all three angles StiefelAdam has lower median final loss on the first spectrum, and Muon on the second. Both show the same ranking change between steps 100 and 500; on the first spectrum StiefelAdam regains the lead by step 1,000. This coincides with different learning-rate schedules and is not evidence that the manifold constraint alone causes the crossover.

Angle effects vary across paired seeds. At $\pi/4$, final-loss ratios to each seed's zero-angle baseline are 1.24, 1.07, and 1.07 for Muon on the first spectrum, versus 1.37, 1.02, and 0.41 for StiefelAdam. On the second spectrum the corresponding ratios are 1.03, 1.08, and 0.94 for Muon and 0.92, 1.05, and 0.94 for StiefelAdam. Three seeds are insufficient to establish a trend or rotation invariance; numerical effects may also matter for the very small first-spectrum StiefelAdam losses.

For the ill-conditioned spectrum, final median $\|W^TW-I\|_F$ remains approximately 1.34 to 1.35 for Muon and 1.8e-6 to 1.9e-6 for StiefelAdam across angles. Their final median distances to $I$ are approximately 1.01 to 1.02 and 6.45 to 6.61, respectively. Their final largest gradient singular values are both around 1e-4. Thus a small gradient or loss does not guarantee closeness to the minimizer in the low-curvature directions.

![Dynamics for target singular values 1 to 10](results/rotation/dynamics_spectrum_0.png)

![Dynamics for target singular values 1 to 0.001](results/rotation/dynamics_spectrum_1.png)

![Gradient and weight spectra, 1 to 10](results/rotation/spectra_spectrum_0.png)

![Gradient and weight spectra, 1 to 0.001](results/rotation/spectra_spectrum_1.png)

## Rotation design

For each seed the original target is $A=USV^T$. The generator applies $A_\phi=R_\phi A R_\phi^T$, where $R_\phi$ is block diagonal, with the same two-dimensional rotation by $\phi$ in each adjacent coordinate pair. If the dimension is odd, the final coordinate stays fixed. Angles are radians, and `phi=None` retains the previous behavior. For even dimensions and $0\leq\phi\leq\pi$, every unit vector, including each eigenvector of $A^TA$, has angle $\phi$ from its rotated counterpart. In odd dimensions that angle depends on the component in the fixed direction.

The quadratic objective is $L(W)=\|A_\phi W-A_\phi\|_F^2$, so its minimizer remains $I$ and $H[Z]=2A_\phi^TA_\phi Z$. The Hessian eigenvectors rotate by $R_\phi$ and its eigenvalues remain unchanged in exact arithmetic. Across all paired targets, the maximum absolute difference in computed Hessian eigenvalues from the unrotated case was 2.89e-5; the largest eigenvalue is approximately 200 for the first spectrum and 2 for the second. $A^TA$ is formed in float32, so the smallest eigenvalues near 2e-6 in the ill-conditioned case have limited accuracy.

Within each seed and angle, both optimizers start with identical $A_\phi$ and the same orthogonal, positive-determinant $W_0$. Across angles, $W_0$ is held fixed, not rotated; therefore this compares different relative orientations of the target and initialization, not pure coordinate equivariance. Initial losses change with angle: their medians for the first spectrum are 4011, 4038, and 4082, and for the second 14.35, 14.31, and 14.24. At fixed seed, the initial random target and weight use the same seed, as in the existing model, so they are not independent samples. Conjugation also rotates target left singular vectors, but the left rotation cancels from the objective norm; the Hessian orientation is what changes.

The saved optimizer settings are the same single-seed sweep winners used in the [earlier experiment](README.md), transferred unchanged to both spectra and all angles. Muon uses decay through step 500; StiefelAdam through step 1,000. Algorithms also differ in adaptation, weight decay, and numerical precision. These results do not isolate position constraint from momentum orthogonalization or prove optimizer coordinate invariance.

## Reproduction and data

```bash
export VAR_STIEFEL_PATH="$HOME/Desktop/VariationalStiefelOptimizer"
python3 stiefel_lingkai/rotation_experiment.py
python3 -m unittest stiefel_lingkai.test_compare_quadratic -v
```

Use `--angles` for space-separated radians, `--spectra START END` for repeatable base-10 singular-value endpoints, and `--help` for other options. Outputs in the chosen directory may be overwritten. The default run used PyTorch 2.5.1, float32 CPU tensors and one thread; optimizer provenance and exact saved hyperparameters are documented in the [earlier experiment](README.md).

The [summary](results/rotation/summary.json) contains angles, per-seed initial and final losses, final median/min/max statistics, Hessian extremes and settings. The 36 compressed trajectory files alongside it contain the full sampled gradient and weight singular spectra, mode energies, loss, norms, and per-step loss-decrease decomposition. Plots show seed medians with interquartile bands for dynamics; spectra are medians by rank at initialization and after the last update. All 36 trajectories were finite and passed paired-initialization, update-count and telescoping-loss checks. The largest absolute decomposition residual was 5.93e-4, on trajectories with initial losses around 4,000. Every zero-angle loss curve exactly reproduced its earlier counterpart.

A clean coordinate-equivariance follow-up would also rotate $W_0$ and compare trajectories after undoing the rotation. More held-out seeds, matched schedules, independent target/initialization seeds, and per-spectrum tuning would help separate angle effects from the existing experimental confounders.