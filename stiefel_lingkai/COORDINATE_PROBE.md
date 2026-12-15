# StiefelAdam coordinate probe

## Protocol status

The supplied protocol and summary describe a 4,000-step, fixed-$W_0$ experiment. Its source manifest, stored $W_0$, bitwise learning-rate sequence, ideal Hessians and exact-model trajectories were not present in the workspace or the searched local downloads/worktrees. Their SHA-256 values in the summary do not reconstruct those arrays. Consequently, the supplied experiment has **not** been rerun and its summary has not been independently verified here. In particular, substituting a freshly generated $W_0$ or learning-rate schedule would violate the protocol.

The supplied summary reports that the public source trajectories stayed within 4.88e-12 relative distance of the saved exact-model trajectories and that rotation changed the full-error first hit from 568 at zero angle to 1,284 and 1,334 at $10^{-6}$ and $10^{-4}$. It also reports first recrosses at 569, 1,285 and 1,335, respectively. These are **reported attachment results**, not new measurements; a first hit is not sustained convergence. The reported compression first hits are 593, 607 and 621, with a recross at 622 for $10^{-4}$.

To reproduce those results, provide `experiments/kappa_dependence/source_manifest.json` and the referenced source arrays and scripts, including the saved $W_0$, exact 4,000-entry learning-rate sequence, ideal Hessians and exact-model trajectories. The source run files named in the summary, including `phi_0ep00_source64.npz`, would allow direct verification if they contain these inputs; otherwise the original source bundle is needed. The public optimizer checkout here is at the pinned commit `dc2e7f76ba011ce08a475abdc826b69a0ce74e49`, but that is not proof of the collaborator's local version.

## Rotation geometry

The previous $100\times100$ experiments used rotations of adjacent coordinate pairs on randomly oriented targets, and those targets did change. Their results do not imply rotational invariance. However, applying that same adjacent-pair rotation to the protocol's diagonal target $\operatorname{diag}(1,1,0.001,0.001)$ rotates only within repeated eigenspaces: $RAR^T=A$ up to floating-point rounding. At $\phi=10^{-4}$ its measured target change is 2.65e-21 in Frobenius norm. A rotation coupling coordinates $(0,2)$ and $(1,3)$ instead mixes strong and weak eigenspaces and changes $A$ by 1.998e-4. This geometry is compatible with the nonzero off-block Hessian perturbations reported in the attachment, but it does not establish that it is the exact unpublished construction.

## Separate one-step test

We ran the unmodified public StiefelAdam in float64 on $A=\operatorname{diag}(1,1,0.001,0.001)$ with a deterministic orthogonal $W_0=\exp(0.2K)$, where the skew matrix $K$ is specified in [coordinate_probe.py](coordinate_probe.py). This $W_0$ is **not** the protocol's missing stored initialization. For each angle, the test rotates both $A$ and $W_0$ by the same strong/weak-plane rotation, and compares one updated matrix with the rotated unperturbed update. This is a coordinate-equivariance test; it is different from the protocol's fixed-$W_0$ experiment and from the previous fixed-initialization target sweep.

We use betas $(0.9,0.95)$, epsilon $10^{-5}$, canonical metric, ForwardEuler and 10 inner iterations. The one-step learning rate 0.03 is taken from the earlier quadratic sweep, **not** from the unavailable protocol sequence. No projection is inserted into the optimizer. The pinned optimizer's own retraction is unmodified.

| Angle | Gradient covariance defect | First-moment defect | Elementwise second-moment defect | Normalized-direction defect | Weight defect / update norm | Weight orthogonality defect |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 | 0 | 0 | 8.39e-16 |
| 1e-6 | 4.04e-16 | 2.64e-16 | 1.83e-6 | 0.00785 | 0.00785 | 4.04e-16 |
| 1e-4 | 7.11e-16 | 2.51e-16 | 1.83e-4 | 0.306 | 0.305 | 8.64e-16 |

Each covariance defect is the Frobenius norm of the rotated result minus the conjugated baseline, divided by the norm of the conjugated baseline. The weight defect is instead divided by the norm of the baseline update, 0.0948. Initial loss is invariant to relative error below 7e-16. As a control, normalizing the same first moment with a single scalar derived from the mean second moment yields direction defects 1.80e-16 and 8.24e-17 at the two nonzero angles. This scalar control is a diagnostic calculation, not an alternative optimizer run.

The results support the proposed mechanism in this example: the gradient and first moment transform as expected, whereas elementwise adaptive normalization does not, and the final one-step weights differ after rotating back despite remaining orthogonal. They do not prove that the exact source protocol's long-run effect is entirely caused by the second moment or that all rotations produce the same effect.

## Reproduce the probe

```bash
python3 stiefel_lingkai/coordinate_probe.py
python3 -m unittest stiefel_lingkai.test_compare_quadratic -v
```

The [saved probe measurements](results/coordinate_probe.json) record the numerical environment and all metrics. The test checks rotation covariance of the gradient, first moment and scalar control, a nonzero adaptive-direction defect, and orthogonality.