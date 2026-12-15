#!/usr/bin/env python3
"""Track StiefelAdam second moments and losses under paired target rotations."""

import argparse
import json
import math
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr

from common.Base import StiefelOptimizers, VariationalStiefelAdam
from common.TrainingScripts import get_lr
from stiefel_lingkai.coordinate_probe import rotation


def problem():
    target = torch.diag(torch.tensor([1.0, 1.0, 0.001, 0.001], dtype=torch.float64))
    generator = torch.tensor([[0.0, 1.0, 0.7, -0.3], [-1.0, 0.0, 0.4, 0.8],
                              [-0.7, -0.4, 0.0, 0.5], [0.3, -0.8, -0.5, 0.0]], dtype=torch.float64)
    return target, torch.matrix_exp(0.2 * generator)


def run_trajectory(angle, rotate_initial, learning_rates):
    target, initial = problem()
    transform = rotation(angle)
    target = transform @ target @ transform.T
    if rotate_initial:
        initial = transform @ initial @ transform.T
    weight = torch.nn.Parameter(initial.clone())
    optimizer = VariationalStiefelAdam([weight], lr=float(learning_rates[0]), betas=(0.9, 0.95),
                                       epsilon=1e-5, expm_method="ForwardEuler",
                                       inner_prod="Canonical", inner_iter=10)
    n_states = len(learning_rates) + 1
    weights = np.empty((n_states, 4, 4))
    moments = np.zeros((n_states, 4, 4))
    first_moments = np.zeros((n_states, 4, 4))
    losses = np.empty(n_states)
    orthogonality = np.empty(n_states)
    distance = np.empty(n_states)
    identity = torch.eye(4, dtype=torch.float64)
    for iteration in range(n_states):
        loss = ((target @ weight - target) ** 2).sum()
        if not torch.isfinite(loss) or not torch.isfinite(weight).all():
            raise RuntimeError(f"nonfinite trajectory at phi={angle}, step={iteration}")
        with torch.no_grad():
            weights[iteration] = weight.detach().numpy()
            losses[iteration] = loss.item()
            orthogonality[iteration] = torch.linalg.norm(weight.T @ weight - identity).item()
            distance[iteration] = torch.linalg.norm(weight - identity).item()
            if iteration:
                moments[iteration] = optimizer.state[weight]["p_Y_buffer"][0].numpy()
                first_moments[iteration] = optimizer.state[weight]["Y_buffer"][0].numpy()
        if iteration == len(learning_rates):
            break
        optimizer.param_groups[0]["lr"] = float(learning_rates[iteration])
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return {"weight": weights, "second_moment": moments, "first_moment": first_moments,
            "loss": losses, "orthogonality": orthogonality, "distance": distance,
            "target": target.numpy(), "initial": initial.numpy(), "learning_rates": learning_rates}


def compare_to_baseline(trial, baseline, angle, rotate_initial):
    transform = rotation(angle).numpy()
    moment = trial["second_moment"]
    weight = trial["weight"]
    if rotate_initial:
        moment = transform.T @ moment @ transform
        weight = transform.T @ weight @ transform
    difference = np.linalg.norm(moment - baseline["second_moment"], axis=(1, 2))
    norm = np.linalg.norm(baseline["second_moment"], axis=(1, 2))
    relative = np.divide(difference, norm, out=np.zeros_like(difference), where=norm > 0)
    deviation = np.linalg.norm(weight - baseline["weight"], axis=(1, 2))
    return relative, difference, deviation


def summarize(runs, angles, mode):
    baseline = runs[(mode, 0.0)]
    rows = []
    diagnostics = {}
    for angle in angles:
        trial = runs[(mode, angle)]
        relative, absolute, weight_deviation = compare_to_baseline(trial, baseline, angle, mode == "coordinate")
        diagnostics[angle] = (relative, absolute, weight_deviation)
        early_end = min(100, len(relative) - 1)
        rows.append({"phi": angle, "initial_loss": float(trial["loss"][0]),
                     "final_loss": float(trial["loss"][-1]),
                     "final_loss_ratio_to_baseline": float(trial["loss"][-1] / baseline["loss"][-1]),
                     "moment_deviation_step_1": float(relative[1]),
                     "moment_deviation_step_10": float(relative[min(10, len(relative) - 1)]),
                     "moment_deviation_mean_first_100": float(relative[1:early_end + 1].mean()),
                     "moment_deviation_final_relative": float(relative[-1]),
                     "moment_deviation_final_absolute": float(absolute[-1]),
                     "final_weight_deviation": float(weight_deviation[-1]),
                     "final_distance_to_identity": float(trial["distance"][-1]),
                     "max_orthogonality_defect": float(trial["orthogonality"].max())})
    nonzero = [row for row in rows if row["phi"] != 0]
    correlations = {}
    for metric in ("moment_deviation_step_1", "moment_deviation_step_10",
                   "moment_deviation_mean_first_100", "moment_deviation_final_relative",
                   "moment_deviation_final_absolute"):
        values = [row[metric] for row in nonzero]
        losses = [row["final_loss"] for row in nonzero]
        if len(values) >= 3 and np.ptp(values) > 0 and np.ptp(losses) > 0:
            correlations[metric] = float(spearmanr(values, losses).statistic)
        else:
            correlations[metric] = None
    return rows, correlations, diagnostics


def plot_results(runs, angles, summaries, diagnostics, output):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for row, mode in enumerate(("fixed", "coordinate")):
        selected = sorted(set((0.0, min(angles), max(angles), min(angles, key=lambda value: abs(value - 1e-4)))))
        for angle in selected:
            trial = runs[(mode, angle)]
            axes[row, 0].plot(trial["loss"], label=f"{angle:g}")
            axes[row, 1].plot(diagnostics[mode][angle][0], label=f"{angle:g}")
        axes[row, 0].set_yscale("log")
        axes[row, 0].set_ylabel(f"{mode}: loss")
        axes[row, 1].set_yscale("log")
        axes[row, 1].set_ylabel("Relative second-moment deviation")
        for record in summaries[mode]:
            if record["phi"] == 0:
                continue
            axes[row, 2].scatter(record["moment_deviation_mean_first_100"], record["final_loss_ratio_to_baseline"],
                                 color="#167482" if record["phi"] > 0 else "#cf5a36")
            if abs(record["phi"]) >= 0.01:
                axes[row, 2].annotate(f"{record['phi']:g}", (record["moment_deviation_mean_first_100"], record["final_loss_ratio_to_baseline"]), fontsize=7)
        axes[row, 2].axhline(1, color="gray", linestyle="--", linewidth=1)
        axes[row, 2].set_xscale("log")
        axes[row, 2].set_yscale("log")
        axes[row, 2].set_xlabel("Mean relative moment deviation, steps 1-100")
        axes[row, 2].set_ylabel("Final loss / zero-angle final loss")
        for ax in axes[row]:
            ax.grid(alpha=0.2)
        axes[row, 0].set_xlabel("Optimizer steps")
        axes[row, 1].set_xlabel("Optimizer steps")
        axes[row, 0].legend(title="phi (rad)", fontsize=7)
    fig.tight_layout()
    fig.savefig(output / "moment_loss.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--angles", type=float, nargs="+", default=[0, -0.4, -0.1, -0.01, -0.001, -0.0001, -0.000001, 0.000001, 0.0001, 0.001, 0.01, 0.1, 0.4])
    parser.add_argument("--output", type=Path, default=ROOT / "stiefel_lingkai/results/moment_rotation")
    args = parser.parse_args()
    if args.steps < 1 or 0 not in args.angles or len(set(args.angles)) != len(args.angles) or not all(math.isfinite(angle) for angle in args.angles):
        parser.error("steps must be positive; angles must be finite, unique, and include zero")
    if StiefelOptimizers.StiefelAdam is None:
        raise RuntimeError("StiefelAdam unavailable; set VAR_STIEFEL_PATH") from StiefelOptimizers.STIEFEL_IMPORT_ERROR
    torch.set_num_threads(1)
    rates = np.asarray([get_lr(index, 0.03, 0.05 * args.steps, args.steps, 6e-5) for index in range(args.steps)])
    args.output.mkdir(parents=True, exist_ok=True)
    runs = {}
    for mode in ("fixed", "coordinate"):
        for index, angle in enumerate(args.angles):
            trial = run_trajectory(angle, mode == "coordinate", rates)
            runs[(mode, angle)] = trial
            np.savez_compressed(args.output / f"{mode}_angle_{index:02d}.npz", phi=np.asarray(angle), **trial)
            print(f"{mode} phi={angle:g} initial_loss={trial['loss'][0]:.8g} final_loss={trial['loss'][-1]:.8g}", flush=True)
    summaries, correlations, diagnostics = {}, {}, {}
    for mode in ("fixed", "coordinate"):
        summaries[mode], correlations[mode], diagnostics[mode] = summarize(runs, args.angles, mode)
    plot_results(runs, args.angles, summaries, diagnostics, args.output)
    metadata = {"steps": args.steps, "angles_radians": args.angles, "dtype": "float64", "device": "cpu",
                "threads": 1, "torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version(),
                "optimizer_path": StiefelOptimizers.VAR_STIEFEL_PATH, "betas": [0.9, 0.95], "epsilon": 1e-5,
                "inner_product": "Canonical", "expm_method": "ForwardEuler", "inner_iter": 10,
                "lr_schedule": {"peak": 0.03, "warmup_fraction": 0.05, "decay_fraction": 1.0, "minimum": 6e-5},
                "summaries": summaries, "spearman_final_loss": correlations}
    (args.output / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()