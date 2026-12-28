#!/usr/bin/env python3
"""Reproduce the updated pure WhiteningShampoo MatrixSimple sweep."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import platform
import shutil
import sys
import time
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common.TrainingScripts import get_lr, make_target_param
from models.model import MatrixSimple
from shampoo_variants.WhiteningShampoo import WhiteningShampoo


CASES = {
    "identity": None,
    "spectrum_0_0": (0, 0),
    "spectrum_0_1": (0, 1),
    "spectrum_0_minus3": (0, -3),
}
LRS = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
BETAS = (0.7, 0.85, 0.95)
SCHEDULES = ("constant", "cosine")
TUNE_SEEDS = (2, 3)
EVAL_SEEDS = (0, 1, 4)


def save_tsv(path, rows):
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def trial(case, n, steps, sample_every, seed, lr, beta2, schedule):
    spectrum = CASES[case]
    target = torch.eye(n) if spectrum is None else make_target_param(n, seed, spectrum).detach()
    model = MatrixSimple(target, seed)
    # Match the paired quadratic comparison's initialization.
    with torch.no_grad():
        if torch.linalg.det(model.W) < 0:
            model.W[:, 0].mul_(-1)
    optimizer = WhiteningShampoo([model.W], lr, pure=True, beta2=beta2)
    config = dict(case=case, seed=seed, lr=lr, beta2=beta2, schedule=schedule)
    trajectory = []
    start = time.perf_counter()
    status, error, completed = "ok", "", 0
    try:
        for step in range(steps + 1):
            _, loss = model()
            value = loss.item()
            if not math.isfinite(value):
                status, error = "nonfinite", f"nonfinite loss at step {step}"
                break
            if step % sample_every == 0 or step == steps:
                trajectory.append({**config, "step": step, "loss": value,
                                   "elapsed_seconds": time.perf_counter() - start})
            if step == steps:
                break
            current_lr = lr if schedule == "constant" else get_lr(
                step, lr, 0.1 * steps, 0.5 * steps, 6e-5
            )
            optimizer.param_groups[0]["lr"] = current_lr
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            completed += 1
        if optimizer.fails:
            status, error = "cholesky_failure", f"{optimizer.fails} Cholesky failures"
    except (RuntimeError, ValueError, AssertionError) as exc:
        status, error = "error", f"{type(exc).__name__}: {exc}"
    result = {**config, "status": status, "error": error, "completed_steps": completed,
              "cholesky_failures": optimizer.fails,
              "final_loss": trajectory[-1]["loss"] if trajectory and completed == steps and status == "ok" else "",
              "elapsed_seconds": time.perf_counter() - start}
    return result, trajectory


def plot_results(output, selections, eval_curves, sweep):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, case in zip(axes.flat, CASES):
        rows = [r for r in eval_curves if r["case"] == case]
        for seed in EVAL_SEEDS:
            series = [r for r in rows if r["seed"] == seed]
            ax.plot([r["step"] for r in series], np.maximum([r["loss"] for r in series], 1e-38),
                    label=f"seed {seed}")
        selected = selections[case]
        ax.set_title(f"{case}: lr={selected['lr']:g}, beta2={selected['beta2']:g}, {selected['schedule']}")
        ax.set_yscale("log")
        ax.set_xlabel("Optimizer steps")
        ax.set_ylabel("MatrixSimple loss")
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle("Updated pure WhiteningShampoo: held-out evaluation seeds")
    fig.tight_layout()
    fig.savefig(output / "best_loss_curves.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, case in zip(axes.flat, CASES):
        for schedule, beta in itertools.product(SCHEDULES, BETAS):
            x, y = [], []
            for lr in LRS:
                matching = [r for r in sweep if r["case"] == case and r["schedule"] == schedule
                            and r["beta2"] == beta and r["lr"] == lr and r["status"] == "ok"]
                x.append(lr)
                y.append(np.median([r["final_loss"] for r in matching])
                         if len(matching) == len(TUNE_SEEDS) else np.nan)
            ax.plot(x, np.maximum(y, 1e-38), marker="o", label=f"{schedule}, beta2={beta:g}")
        ax.set_title(case)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Peak/constant learning rate")
        ax.set_ylabel("Median tuning final loss")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
    fig.suptitle("Learning-rate and decay sweep (two tuning seeds)")
    fig.tight_layout()
    fig.savefig(output / "sweep_final_loss.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory; must not already exist")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--sample-every", type=int, default=10)
    args = parser.parse_args()
    if args.n < 2 or args.steps < 1 or args.sample_every < 1:
        parser.error("n must be >= 2, and steps and sample-every must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    source = ROOT / "shampoo_variants/WhiteningShampoo.py"
    shutil.copyfile(source, args.output / "WhiteningShampoo_snapshot.py")
    metadata = {
        "n": args.n, "steps": args.steps, "sample_every": args.sample_every,
        "cases": CASES, "learning_rates": LRS, "beta2_values": BETAS, "schedules": SCHEDULES,
        "tuning_seeds": TUNE_SEEDS, "evaluation_seeds": EVAL_SEEDS,
        "selection": "minimum median final loss over both tuning seeds, independently per target",
        "cosine_schedule": {"warmup_fraction": 0.1, "decay_end_fraction": 0.5, "min_lr": 6e-5},
        "optimizer": "WhiteningShampoo(pure=True); existing AdaGrad grafting is enabled",
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "python": sys.version, "torch": torch.__version__, "platform": platform.platform(),
        "torch_threads": torch.get_num_threads(),
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    sweep, sweep_curves = [], []
    configs = list(itertools.product(CASES, SCHEDULES, BETAS, LRS, TUNE_SEEDS))
    for index, (case, schedule, beta, lr, seed) in enumerate(configs, 1):
        result, curves = trial(case, args.n, args.steps, args.sample_every, seed, lr, beta, schedule)
        sweep.append(result)
        sweep_curves.extend(curves)
        print(f"[{index}/{len(configs)}] {case} {schedule} beta2={beta:g} lr={lr:g} seed={seed}: "
              f"{result['status']} {result['final_loss']}", flush=True)
    save_tsv(args.output / "sweep.tsv", sweep)
    save_tsv(args.output / "sweep_curves.tsv", sweep_curves)
    selections = {}
    for case in CASES:
        options = []
        for schedule, beta, lr in itertools.product(SCHEDULES, BETAS, LRS):
            rows = [r for r in sweep if r["case"] == case and r["schedule"] == schedule
                    and r["beta2"] == beta and r["lr"] == lr]
            if len(rows) == len(TUNE_SEEDS) and all(r["status"] == "ok" for r in rows):
                options.append({"schedule": schedule, "beta2": beta, "lr": lr,
                                "median_tuning_loss": float(np.median([r["final_loss"] for r in rows]))})
        if not options:
            raise RuntimeError(f"No valid configurations for {case}; see sweep.tsv")
        selections[case] = min(options, key=lambda x: x["median_tuning_loss"])
    (args.output / "selected.json").write_text(json.dumps(selections, indent=2) + "\n")
    evaluations, eval_curves = [], []
    for case, seed in itertools.product(CASES, EVAL_SEEDS):
        selected = selections[case]
        result, curves = trial(case, args.n, args.steps, args.sample_every, seed,
                               selected["lr"], selected["beta2"], selected["schedule"])
        evaluations.append(result)
        eval_curves.extend(curves)
        print(f"eval {case} seed={seed}: {result['status']} {result['final_loss']}", flush=True)
    save_tsv(args.output / "evaluation.tsv", evaluations)
    save_tsv(args.output / "evaluation_curves.tsv", eval_curves)
    if any(row["status"] != "ok" for row in evaluations):
        raise RuntimeError("Evaluation failures recorded in evaluation.tsv")
    plot_results(args.output, selections, eval_curves, sweep)


if __name__ == "__main__":
    main()
