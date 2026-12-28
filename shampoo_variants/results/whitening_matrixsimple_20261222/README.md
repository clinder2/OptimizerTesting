# Updated WhiteningShampoo: MatrixSimple sweep

The existing `WhiteningShampoo(pure=True)` implementation was used unchanged;
despite its name, its current update is AdaGrad-grafted. The exact source used
is saved in `WhiteningShampoo_snapshot.py`. This run does not overwrite the
earlier quadratic results.

On CPU, we ran 1,000 updates on 100-by-100 matrices. For each target, we
independently selected the lowest median final loss over tuning seeds 2 and 3
from learning rates 0.03, 0.1, 0.3, 1, 3, 10; beta2 values 0.7, 0.85, 0.95;
and constant or warmup/cosine learning-rate schedules. The cosine schedule
matches the previous quadratic run: 10% warmup, decay ending at 50%, and a
minimum learning rate of 0.00006. Evaluation used the selected settings on
held-out seeds 0, 1, and 4.

| Target | Learning rate | beta2 | Schedule | Held-out final loss, median (min to max) |
|---|---:|---:|---|---:|
| Identity | 0.3 | 0.85 | constant | 1.08e-29 (1.07e-29 to 1.25e-29) |
| Singular values 1 to 1 | 3 | 0.95 | cosine | 2.67e-14 (2.50e-14 to 2.71e-14) |
| Singular values 1 to 10 | 0.3 | 0.95 | constant | 2.92e-4 (2.67e-4 to 4.32e-2) |
| Singular values 1 to 0.001 | 1 | 0.95 | cosine | 1.37e-3 (1.37e-3 to 1.39e-3) |

The 1-to-10 target is sensitive to initialization: seed 0 ends at 0.0432,
while the other two finish below 0.0003. The 1-to-0.001 case plateaus near
0.0014 at this horizon. Three selected beta2 values lie on the grid boundary
0.95, so this is not evidence that the global optimum was found. The identity
and 1-to-1 cases are mathematically equivalent in exact arithmetic but differ
numerically because the latter constructs a random orthogonal target; their
near-machine-precision losses should not be overinterpreted.

Of 288 sweep trials, 278 completed without Cholesky failures and 10 reported at
least one; failing trials were excluded from selection. All 12 evaluations
completed without failures. Missing points in the sweep plot indicate excluded
configurations. Losses are sampled every 10 updates, including steps 0 and
1,000; selection uses the final loss, not the lowest intermediate loss.

- `best_loss_curves.png`: all held-out loss curves for the selected settings.
- `sweep_final_loss.png`: median tuning loss for each grid setting.
- `sweep.tsv`, `sweep_curves.tsv`: every trial, status, and sampled trajectory.
- `evaluation.tsv`, `evaluation_curves.tsv`: held-out outcomes and trajectories.
- `selected.json`, `metadata.json`: selections, full grid, and environment.

To reproduce, use a **new** output directory:

```sh
.venv/bin/python shampoo_variants/whitening_matrixsimple_sweep.py \
  --output shampoo_variants/results/whitening_matrixsimple_reproduction
```

Previous results used different hyperparameters and seeds, and the previous
report does not establish a clean version-controlled pre-change baseline. Do
not attribute the numerical differences solely to the update change.
