# Second moment and loss under rotation

## Findings

The previous one-step probe showed equality of the **initial** losses, not equality of final losses. In this 2,000-step sweep, StiefelAdam's final loss changes with angle even when the entire initial problem is rotated into an equivalent coordinate system. For example, at $\phi=0$ the final loss is 1.09e-16; at $\phi=0.1$ it is 5.54e-8 in the coordinate control. At $\phi=-0.001$ the coordinate-control loss is 4.66e-17, lower than the zero-angle loss. These are endpoint comparisons for one deterministic initialization, not estimates of general performance.

The Spearman rank association between mean relative second-moment deviation during steps 1-100 and final loss is **0.972** for the fixed-start sweep and **0.741** for the coordinate control, over the 12 nonzero angles. Both quantities also change with $|\phi|$, which is a shared cause of this association. A sign-matched check is less supportive of a general rule: the sign with the larger early deviation also has the worse final loss in 6 of 6 $+\phi/-\phi$ pairs for the fixed-start experiment, but only 1 of 6 for the coordinate control. For example, at $|\phi|=0.1$ the coordinate-control early deviations are 0.157 for the positive angle and 0.230 for the negative angle, while the respective final losses are 5.54e-8 and 1.49e-9. Thus larger moment deviation does not reliably mean worse loss under a matched-angle coordinate change.

These are descriptive statistics for a small, deliberately chosen angle grid. They are not independent samples, do not establish causality, and depend on the definition of deviation, initialization, learning-rate schedule and stopping time. The zero-angle final loss is tiny, so very large loss ratios should be read alongside absolute losses and distances to $I$, not as evidence of numerical precision by themselves. No additional intervention was made on the second-moment rule; the separate [one-step probe](COORDINATE_PROBE.md) tests the proposed elementwise-normalization mechanism.

![Loss, moment deviation, and angle-by-angle association](results/moment_rotation/moment_loss.png)

The middle panels show deviation relative to the zero-angle second moment at the same step. The right panels show final loss relative to zero-angle final loss against the mean early deviation; blue points are positive angles and orange points negative angles.

## Angle-by-angle measurements

`Early deviation` is the mean over steps 1-100 of the relative Frobenius deviation described below. `Final loss` is evaluated after update 2,000.

| $\phi$ (radians) | Fixed-start early deviation | Fixed-start final loss | Coordinate-control early deviation | Coordinate-control final loss |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 1.09e-16 | 0 | 1.09e-16 |
| -0.4 | 0.231 | 1.24e-8 | 0.844 | 7.59e-9 |
| -0.1 | 0.0409 | 1.99e-9 | 0.230 | 1.49e-9 |
| -0.01 | 0.00767 | 1.65e-13 | 0.0227 | 1.75e-13 |
| -0.001 | 0.00376 | 1.99e-16 | 0.00481 | 4.66e-17 |
| -0.0001 | 0.00231 | 3.26e-16 | 0.00238 | 8.58e-17 |
| -0.000001 | 5.63e-5 | 9.72e-17 | 5.69e-5 | 2.86e-16 |
| 0.000001 | 5.79e-5 | 1.74e-16 | 5.86e-5 | 1.35e-16 |
| 0.0001 | 0.00230 | 1.82e-16 | 0.00235 | 6.81e-17 |
| 0.001 | 0.00361 | 1.93e-16 | 0.00428 | 1.16e-16 |
| 0.01 | 0.00968 | 1.67e-11 | 0.0200 | 1.49e-11 |
| 0.1 | 0.130 | 4.97e-8 | 0.157 | 5.54e-8 |
| 0.4 | 0.680 | 1.81e-7 | 0.528 | 9.37e-8 |

In the fixed-start experiment, final $\|W-I\|_F$ is 5.58e-6 at zero angle, 0.223 at 0.1 radians and 0.426 at 0.4 radians. For the corresponding coordinate-control runs it is 5.58e-6, 0.235 and 0.306. The objective weights the weak directions by $10^{-6}$, so low absolute loss does not necessarily mean a small weight error. The largest orthogonality defect across all states and trials is below 2.0e-15.

## Design and measurements

The common base target is $A_0=\operatorname{diag}(1,1,0.001,0.001)$, with $L(W)=\|AW-A\|_F^2$. The orthogonal initial matrix is $W_0=\exp(0.2K)$, where the deterministic skew matrix $K$ is specified in [moment_rotation.py](moment_rotation.py). No random seed, data sampling or external projection is used. Each angle rotates the two strong/weak coordinate pairs using the existing [rotation helper](coordinate_probe.py).

Two conditions answer different questions:

- **Fixed start:** $A_\phi=RA_0R^T$ and every trial starts from the identical numerical $W_0$. Only $\phi$ changes. Initial loss can change because the objective changes relative to the fixed weight.
- **Coordinate control:** $A_\phi=RA_0R^T$ and $W_{0,\phi}=RW_0R^T$. This changes only the coordinate representation of the same starting problem. Initial losses agree within 1e-14; deviations later measure lack of coordinate equivariance. The two conditions have identical zero-angle trajectories.

For fixed start, the moment deviation at step $t$ is $\|p_t(\phi)-p_t(0)\|_F/\|p_t(0)\|_F$. For the coordinate control, the rotated trial's matrix is first mapped back, giving $\|R^Tp_t(\phi)R-p_t(0)\|_F/\|p_t(0)\|_F$. Here $p_t$ is the public optimizer's **uncorrected, elementwise** `p_Y_buffer`, recorded after update $t$; it is not intrinsically a covariant matrix tensor. The second formula measures the defect against a hypothetical conjugation-equivariant rule, not an assertion that the elementwise buffer should transform that way. Deviations are undefined at step 0, when all buffers are zero, and that step is excluded from averages. Final baseline moment norm is only 3.48e-12, so late relative deviations can be sensitive to a small denominator; both absolute and relative final deviations are retained in the summary.

All trials use the same zero-initialized optimizer buffers, float64 CPU arithmetic, one thread, the unmodified public StiefelAdam, betas $(0.9,0.95)$, epsilon $10^{-5}$, canonical metric, ForwardEuler and 10 inner iterations. The identical 2,000-entry learning-rate sequence uses the repository cosine schedule: peak 0.03, warmup fraction 0.05, decay fraction 1.0, minimum 6e-5. The public optimizer checkout is commit `dc2e7f76ba011ce08a475abdc826b69a0ce74e49`; its source-file hashes are recorded in the [earlier report](README.md). This is a new experiment, not a reconstruction of the attached protocol.

## Reproduce and inspect

```bash
python3 stiefel_lingkai/moment_rotation.py
python3 -m unittest stiefel_lingkai.test_compare_quadratic -v
```

The [summary](results/moment_rotation/summary.json) contains each angle's initial and final loss, early and final moment deviations, weight errors, orthogonality and descriptive correlations. The 26 compressed files in the same directory retain $W$, first and second moment matrices, loss, orthogonality and distance to $I$ at every state, plus the target, initial weights and exact learning-rate sequence. Index 0 is before any update; index $t$ is after $t$ updates. Each file stores its angle; filenames use the angle's index in the summary. `--help` describes the optional angle grid, horizon and output directory. Running into the same output directory overwrites matching files.

All 26 saved trials passed checks for identical schedules, fixed or conjugate initializations, fixed target eigenvalues, finite trajectories and orthogonality; the zero-angle trajectories match exactly across the two conditions. The trajectory regression test also verifies that the saved first updated weight and second moment match the independent one-step probe.