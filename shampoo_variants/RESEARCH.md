# Shampoo toy-problem investigation

## Summary

On an Apple M2 Max CPU, the cached CSI experiment gave competitive loss at much lower measured loop time than the existing stacked implementations. This is a result for these small workloads and implementations, not evidence that CSI is generally superior or that Cholesky itself is faster. Triangular transformations can also yield non-descent directions, so the guarded design is a research prototype, not a production optimizer.

The original SCI constructor ignores its supplied decay: it passes `beta2` as the parent's `p` argument, leaving the parent's `beta2` at 0.85. `sci_decay_fixed` corrects this in the benchmark without modifying the original. The selected decay was 0.85 on both tasks, so these two selected runs coincide. The original implementation is retained unchanged for comparison.

## Protocol and artifacts

- CPU only, float32, one PyTorch and one native BLAS/OpenMP thread. The actual command-line interpreter was the base Miniconda Python, PyTorch 2.5.1. The machine has 12 cores and 64 GiB RAM. See `results/controlled/environment.json`.
- Tune each variant separately on the same two seeds, using learning rates 0.03, 0.15, 0.6 and EMA decay 0.85, 0.95. Select the lowest mean final validation loss; for the quadratic this is the objective itself. The 288 individual runs and selections are in `results/controlled/sweep.tsv` and `best.tsv`. The MLP validation data is distinct from training data; test data is distinct from both.
- Tuning: 30 steps, 12-by-12 quadratic or width-8 MLP with 128 training and validation samples. Held-out scale: 100 steps, three new seeds 10-12, 32-by-32 quadratic or width-16 MLP with 512 samples per split. This is scaled up relative to the sweep, but remains a toy CPU experiment. The quadratic uses the repository's `MatrixSimple`, target singular values from 1 to 0.001, and squared error. The MLP uses the repository architecture and binary uniform-vs-normal synthetic dataset, with one full-batch update per step; bias vectors use SGD at the same constant learning rate. All matrix optimizers use AdaGrad grafting.
- `scale.tsv` records configuration, final train/validation/test losses, MLP test accuracy, wall time, optimizer time, CPU time and failure counts. `scale_curves.tsv` contains every step, including elapsed time and validation metrics. `summary.tsv` reports medians and ranges. `sensitivity.tsv` contains a separate larger-size whitening grid: these seeds were already used for evaluation, so it is exploratory, not a new held-out result.
- `profile_operators.tsv` contains 10-step PyTorch profiler CPU operator counts, inclusive/self times and net self CPU allocation activity for each seed. `profile.tsv` times include profiler instrumentation and are not comparable to uninstrumented `scale.tsv`. `factor_seconds` in the research optimizer directly times factor computations, inclusive of Cholesky/roots/solves; original implementations lack this instrumentation. Operator self-times are exclusive, while total times are inclusive; do not sum inclusive parent and child events.
- `memory.tsv` uses a fresh process for each variant at seed 10. Process peak RSS was 244.2-247.6 MiB, dominated by interpreter/libraries; its increase from the post-import high-water mark was 36.2-39.3 MiB. This is not optimizer-state memory or a reliable ranking of these tiny variants. The normal scale file's peak RSS is cumulative within one process and is not suitable for comparing variants. The profiler's allocation entries are net event-level CPU memory changes, not peak memory or total allocation volume.
- Figures: [loss versus steps and time](results/controlled/loss_curves.png), [loop time and CPU use](results/controlled/time_resources.png), [operator self-time breakdown](results/controlled/operator_profile.png), and [isolated-process memory](results/controlled/memory.png). Loss curves show medians at matching steps, and the time axis uses the median elapsed time at each step, not a time-to-target estimator.
- Files directly under `results/` are the earlier 10-variant measurements with OpenBLAS using 12 threads despite PyTorch being set to one. They are retained for transparency, but are **not** the controlled measurements below.

Time includes forward/backward, optimizer, per-step train and validation evaluation, and Python overhead; the optimizer timer includes the bias SGD step. There is no separate warmup or randomization of execution order, and runs take only hundredths of a second. Treat small time differences as noisy. The scalar-factor path, damping, root methods, failure handling and graft epsilon differ among originals, so the comparisons are end-to-end implementation comparisons, not clean one-variable ablations.

## Existing optimizers

Median final loss and wall seconds over three scaled seeds. Quadratic loss is the training objective; MLP loss is validation BCE. The individual outcomes and independent MLP test metrics are in the TSV files.

| Variant | Quadratic loss | Quadratic seconds | MLP validation loss | MLP seconds |
| --- | ---: | ---: | ---: | ---: |
| stacked | 0.00455 | 0.148 | 0.440 | 0.395 |
| stacked_chol | 0.00537 | 0.266 | 0.432 | 0.644 |
| sci_original | 0.00662 | 0.053 | 0.420 | 0.144 |
| sci_decay_fixed | 0.00662 | 0.053 | 0.420 | 0.144 |
| whitening_original | 715.69 | 0.025 | 0.699 | 0.067 |
| eigh | 0.00565 | 0.028 | 0.433 | 0.070 |
| sci_exact | 0.01350 | 0.033 | 0.444 | 0.082 |
| csi | 0.00503 | 0.052 | 0.448 | 0.139 |
| csi_cached | 0.00486 | 0.023 | 0.420 | 0.065 |
| csi_guard | 0.00486 | 0.023 | 0.420 | 0.067 |
| whiten_solve | 715.76 | 0.021 | 0.702 | 0.059 |
| diagonal | 0.00893 | 0.020 | 0.411 | 0.055 |

The stacked quadratic losses have large outliers: ranges were 0.00292-0.617 (stacked) and 0.00455-0.314 (stacked_chol). Original whitening's small-problem choice, learning rate 0.6, transferred poorly. In the exploratory larger-size grid, original whitening with decay 0.85 and learning rate 0.03 achieved median quadratic loss 0.0160, versus 715.69 at the selected 0.6/0.95 setting. On the MLP 0.03/0.85 achieved median validation loss 0.445 versus 0.699 at selected 0.6/0.85. These are exploratory comparisons on evaluation seeds, not held-out retuned scores. A finite loss was labeled `ok`, so large finite values are not automatically flagged as divergence.

The controlled profile attributes much of stacked runtime to optimizer/Python dispatch and many small matrix operations, not just `aten::linalg_cholesky_ex`. The exact-eigh reference is much faster here than the uncompiled iterative stacked root. Direct full-loop timing also favors `whiten_solve` over the original inverse-based whitening, but the implementations differ in graft epsilon and numerical paths, and they eventually diverge in some sensitivity runs; this is not a proven drop-in replacement. The earlier unconstrained OpenBLAS run made triangular solves appear very expensive because those calls used many threads; this demonstrates why native thread control matters.

Implementation-specific caveats:

- `StackedShampoo` uses the complement convention for its `beta2` group field, and accumulates its 0.001 diagonal regularization into stored statistics on every step. Its `ComputePower` returns identity for 1-by-1 factors, affecting the MLP output layer. The Cholesky and default paths use different power iterations and right-factor orientation.
- Original SCI uses 10 Newton-Schulz square-root iterations, then adds 0.1 identity before Cholesky; the research SCI instead uses an eigendecomposition of the 0.001-regularized statistic. They are different algorithms, not just different implementations of the same regularization. Original SCI constructs an identity on CPU, so this study does not claim accelerator compatibility.
- Original whitening uses `pure=False`, explicit inverses and grafting with a different small denominator; `whiten_solve` uses triangular solves and regularizes by 0.001. Its failure path does not expose a complete failure counter.
- `power_iters=12` applies to stacked and iterative research CSI. It does not govern exact eigendecomposition, original SCI's ten iterations, or whitening's direct solve. The original SCI's effective decay is recorded separately in the TSV.

## New designs and mathematical interpretation

For a regularized positive definite statistic $A$ and $C=\operatorname{chol}(A)$ with $A=CC^T$, the research methods apply a left factor and the transpose of a separately computed right factor. For equal left/right matrices, the matrix diagnostic uses $F G F^T$.

| Design | Factor | Performance and caveat |
| --- | --- | --- |
| `eigh` | Symmetric $A^{-1/4}$ from `torch.linalg.eigh` | Reference direction; 0.028 s quadratic, 0.070 s MLP. Symmetric positive definite factors guarantee a descent direction for nonzero gradients. |
| `sci_exact` | $\operatorname{chol}(A^{1/2})^{-1}$ | Square root, Cholesky, triangular solve. 0.033 s quadratic and 0.082 s MLP; generally a rotated, nonsymmetric factor, not the symmetric inverse fourth root. |
| `csi` | Approximate $C^{-1/2}$ with 12 coupled Newton-Schulz iterations | Cholesky, then inverse square root. 0.052 s quadratic and 0.139 s MLP. Equal only in special cases to $A^{-1/4}$; iteration behavior on nonsymmetric, ill-conditioned triangular matrices needs more testing. |
| `csi_cached` | Same as CSI, refresh every five steps | 0.023 s quadratic and 0.065 s MLP, with similar observed final losses here. Statistics still update every step. This changes staleness as well as runtime. |
| `csi_guard` | Cached CSI; replace a non-descent per-parameter direction with the gradient | 0.023 s quadratic and 0.067 s MLP; no fallbacks triggered in these scaled runs. A forced-ascent unit test exercises the fallback. It does not catch all finite-precision failures or guarantee a decrease at finite learning rate. |
| `whiten_solve` | $C^{-1}$ via triangular solve | A stronger scalar-equivalent $-1/2$ power, not a $-1/4$ replacement; fast but the selected learning rate transferred badly. |
| `diagonal` | $\operatorname{diag}(A)^{-1/4}$ | 0.020 s quadratic and 0.055 s MLP, but discards cross-coordinate information. This prototype still stores full statistics, so it is not a memory-optimized diagonal implementation. |

For scalar or diagonal $A$, $C^{-1/2}=A^{-1/4}$, whereas $C^{-1}=A^{-1/2}$. For general matrices $C^{-1/2}$ and $A^{-1/4}$ are different. The whitening identity $C^{-1} A C^{-T}=I$ does not imply that applying $C^{-1} G C^{-T}$ is equivalent to applying symmetric inverse roots in the original coordinates. Grafting changes magnitude, not direction.

`matrix_diagnostics.tsv` uses one fixed randomly rotated 8-by-8 matrix at each condition number, float64, 12 CSI iterations and 256 independent random gradients, with the same factor on both sides. At condition $10^6$, the CSI inverse-square-root residual was about $2\times10^{-14}$, yet 11.3% of sampled update directions had negative gradient inner product; original-style triangular whitening had 35.5%, exact SCI had 1.6%, and symmetric `eigh` had none. This is a constructed diagnostic, not an observed rate in training; its small residual verifies the triangular matrix function, not equivalence to the symmetric Shampoo root. Ordering and scaling of coordinates matter for Cholesky.

## Literature and next experiments

- [Original Shampoo](https://proceedings.mlr.press/v80/gupta18a.html) defines structured inverse-root preconditioning; [Scalable Shampoo](https://arxiv.org/html/2002.09018v2), sections 3 and Appendix D, discusses blocking, delayed roots, damping, iterative roots, warm starts and precision. Those guarantees do not automatically apply to nonsymmetric CSI updates.
- [Distributed Shampoo](https://arxiv.org/html/2309.06497v1), sections 3-5, compares eigendecomposition and iterative roots, uses periodic refresh and evaluates loss, quality and time to target. Its high-quality multi-GPU conclusions cannot be transferred directly to this CPU microbenchmark.
- [Purifying Shampoo](https://arxiv.org/html/2506.03595v2), sections 3-4, analyzes scaling, grafting and stale eigenspaces, and proposes eigenvalue correction and adaptive refresh. Our fixed five-step cache is a simple ablation, not its adaptive algorithm.
- [Optimal whitening and decorrelation](https://arxiv.org/html/1512.00809v4), sections 3 and 5, explains rotational freedom and Cholesky ordering. [Understanding SOAP from gradient whitening](https://arxiv.org/html/2509.22938v1), sections 3-6, studies an idealized Kronecker setting and distinguishes real-label batch-gradient estimates from the model-sampled Fisher. Neither implies the asymmetric updates here are equivalent to standard Shampoo.

Next: correct the SCI constructor and scalar root in a separately tested baseline; test matching damping and right-factor orientations; add factor residual and nonfinite/conditioning checks with protected fallback; benchmark cache frequencies and warm-start iterations; evaluate time-to-predeclared-loss targets, more seeds, minibatches, larger dimensions and an independently retuned test set. Also benchmark accelerator implementations with synchronization and appropriately controlled native/accelerator resources. No GPU or real-world workload was evaluated here.

## Reproduce

From the repository root, with the dependencies in `pyproject.toml` installed:

```sh
python3 -m unittest shampoo_variants.test_research_optimizer -v
python3 -m shampoo_variants.research_benchmark sweep
python3 -m shampoo_variants.research_benchmark scale
python3 -m shampoo_variants.research_benchmark profile
python3 -m shampoo_variants.research_benchmark memory
python3 -m shampoo_variants.research_benchmark sensitivity
python3 -m shampoo_variants.research_report
```

These commands overwrite the corresponding files in `results/controlled`. `--quick` is for smoke testing and also overwrites that phase's output. Run timing phases sequentially without other compute-intensive processes; numerical libraries and hardware can substantially change timings.