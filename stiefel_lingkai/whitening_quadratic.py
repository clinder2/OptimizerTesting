#!/usr/bin/env python3
"""lr grid search for pure WhiteningShampoo (OPTS.WS), then quadratic eval.

Evaluation reuses compare_quadratic.run_trial and writes new
spectrum_*_WHITENING_SHAMPOO_seed_*.npz files next to the existing results;
nothing existing is overwritten.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "stiefel_lingkai"))

import numpy as np
import torch

from common.Base import OPTS
from common.TrainingScripts import grid_Search_Quad
from compare_quadratic import HP_DIR, load_hyperparams, run_trial

NAME = "WHITENING_SHAMPOO"
LRS = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--spectra", type=float, nargs=2, action="append", metavar=("START", "END"))
    parser.add_argument("--sample-every", type=int, default=10)
    parser.add_argument("--output", type=Path, default=ROOT / "stiefel_lingkai/results/preliminary")
    args = parser.parse_args()
    torch.set_num_threads(1)
    spectra = args.spectra or [[0, 0], [0, 1], [0, -3]]

    # Reuse the Muon quadratic schedule; only lr is searched.
    base = {k: v for k, v in load_hyperparams()["MUON"].items()
            if k in ("warmup_iters", "lr_decay_iters", "min_lr")}
    base.update(max_iters=args.steps, beta2=0.85)

    sweep = []
    for lr in LRS:
        hp = dict(base, lr=lr)
        try:
            res = grid_Search_Quad(OPTS.WS, hp, args.n, rand_seed=2)
            loss = float(res["loss"])
        except Exception as exc:
            print(f"lr={lr}: failed ({exc!r})", flush=True)
            loss = float("nan")
        if not np.isfinite(loss):
            loss = float("inf")
        sweep.append({"lr": lr, "loss": loss})
        print(f"lr={lr}: final loss={loss:.6g}", flush=True)
    best = min(sweep, key=lambda r: r["loss"])
    if not np.isfinite(best["loss"]):
        raise RuntimeError("all lr values diverged")
    hp = dict(base, lr=best["lr"])
    print(f"best lr={best['lr']}", flush=True)

    HP_DIR.mkdir(parents=True, exist_ok=True)
    (HP_DIR / f"Quad(n={args.n})_WS_pure_lr_grid_hp.json").write_text(
        json.dumps({**hp, "loss": best["loss"], "sweep": sweep}, indent=2) + "\n")

    args.output.mkdir(parents=True, exist_ok=True)
    summary = []
    for spectrum in spectra:
        trials = []
        for seed in args.seeds:
            trial = run_trial(OPTS.WS, hp, args.n, seed, spectrum, args.steps, args.sample_every)
            trials.append(trial)
            name = f"spectrum_{spectrum[0]:g}_{spectrum[1]:g}_{NAME}_seed_{seed}.npz"
            np.savez_compressed(args.output / name, **trial)
            print(f"{spectrum} {NAME} seed={seed}: loss={trial['loss'][-1]:.6g}, "
                  f"time={trial['elapsed_seconds']:.2f}s", flush=True)
        summary.append({"spectrum": spectrum, "optimizer": NAME,
                        "final_loss": {"median": float(np.median([t["loss"][-1] for t in trials])),
                                       "min": float(np.min([t["loss"][-1] for t in trials])),
                                       "max": float(np.max([t["loss"][-1] for t in trials]))}})
    meta = {"n": args.n, "steps": args.steps, "seeds": args.seeds, "spectra": spectra,
            "hyperparameters": hp, "lr_sweep": sweep, "summary": summary}
    (args.output / f"summary_{NAME}.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
