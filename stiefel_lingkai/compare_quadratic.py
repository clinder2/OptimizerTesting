#!/usr/bin/env python3
"""Paired Muon and StiefelAdam trajectories on the repository quadratic."""

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common.Base import OPTS, StiefelOptimizers, make_optimizer
from common.TrainingScripts import get_lr, make_target_param
from models.model import MatrixSimple


HP_DIR = ROOT / "common/results/data/optimalHyperParams"
OPTIMIZERS = (OPTS.MUON, OPTS.STIEFEL_ADAM)


def load_hyperparams():
    result = {}
    for optimizer in OPTIMIZERS:
        path = HP_DIR / f"MuonvSteifelAdamV1_Quad_(n=100)_{optimizer.name}_hp.json"
        result[optimizer.name] = json.loads(path.read_text())
    return result


def run_trial(optimizer_type, hp, n, seed, spectrum, steps, sample_every, phi=None):
    target = make_target_param(n, seed, spectrum, phi=phi).detach()
    model = MatrixSimple(target, seed)
    with torch.no_grad():
        if torch.linalg.det(model.W) < 0:
            model.W[:, 0].mul_(-1)
    optimizer = make_optimizer(optimizer_type, [model.W], hp)
    eigenvalues, eigenvectors = torch.linalg.eigh(model.P.double())
    identity = torch.eye(n, dtype=model.W.dtype)
    iterations = sorted(set(range(0, steps + 1, sample_every)) | {steps})
    values = {key: [] for key in (
        "loss", "gradient_norm", "gradient_top_sv", "weight_top_sv",
        "orthogonality", "weight_distance", "top_mode_energy", "bottom_mode_energy",
        "gradient_singular_values", "weight_singular_values", "first_order",
        "curvature", "actual_decrease", "update_gradient_cosine",
    )}
    start = time.perf_counter()
    for iteration in range(steps + 1):
        gradient, loss = model()
        if not torch.isfinite(loss) or not torch.isfinite(gradient).all():
            raise RuntimeError(f"nonfinite trajectory: {optimizer_type.name}, seed={seed}, step={iteration}")
        if iteration in iterations:
            with torch.no_grad():
                weight = model.W.detach()
                gradient = gradient.detach()
                gradient_sv = torch.linalg.svdvals(gradient)
                weight_sv = torch.linalg.svdvals(weight)
                error = (weight - identity).double()
                mode_energy = (eigenvectors.T @ error).square().sum(dim=1)
                values["loss"].append(loss.item())
                values["gradient_norm"].append(torch.linalg.norm(gradient).item())
                values["gradient_top_sv"].append(gradient_sv[0].item())
                values["weight_top_sv"].append(weight_sv[0].item())
                values["orthogonality"].append(torch.linalg.norm(weight.T @ weight - identity).item())
                values["weight_distance"].append(torch.linalg.norm(error).item())
                values["top_mode_energy"].append(mode_energy[-1].item())
                values["bottom_mode_energy"].append(mode_energy[0].item())
                values["gradient_singular_values"].append(gradient_sv.numpy())
                values["weight_singular_values"].append(weight_sv.numpy())
        if iteration == steps:
            break
        lr = get_lr(iteration, hp["lr"], hp["warmup_iters"] * steps,
                    hp["lr_decay_iters"] * steps, hp["min_lr"])
        for group in optimizer.param_groups:
            group["lr"] = lr
        loss.backward()
        with torch.no_grad():
            before = model.W.detach().clone()
            grad = model.W.grad.detach().clone()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            update = before - model.W
            first = torch.sum(grad * update).item()
            curvature = torch.sum(update * (model.P @ update)).item()
            after = model()[1].item()
            denom = torch.linalg.norm(grad) * torch.linalg.norm(update)
            values["first_order"].append(first)
            values["curvature"].append(curvature)
            values["actual_decrease"].append(loss.item() - after)
            values["update_gradient_cosine"].append((torch.sum(grad * update) / denom).item() if denom > 0 else 0.0)
    values = {key: np.asarray(value) for key, value in values.items()}
    values["iterations"] = np.asarray(iterations)
    values["hessian_eigenvalues"] = (2 * eigenvalues).numpy()
    values["elapsed_seconds"] = np.asarray(time.perf_counter() - start)
    return values


def plot_results(runs, spectra, output):
    colors = {"MUON": "#d45b34", "STIEFEL_ADAM": "#166b78"}
    metrics = [("loss", "Loss"), ("gradient_top_sv", "Gradient largest singular value"),
               ("orthogonality", r"$\|W^TW-I\|_F$"), ("weight_distance", r"$\|W-I\|_F$"),
               ("top_mode_energy", "Top-mode error energy"),
               ("bottom_mode_energy", "Bottom-mode error energy")]
    fig, axes = plt.subplots(len(metrics), len(spectra), figsize=(5 * len(spectra), 17), squeeze=False)
    for column, spectrum in enumerate(spectra):
        for row, (metric, label) in enumerate(metrics):
            ax = axes[row, column]
            for name in colors:
                trials = runs[(tuple(spectrum), name)]
                data = np.stack([trial[metric] for trial in trials])
                median = np.median(data, axis=0)
                low, high = np.quantile(data, [0.25, 0.75], axis=0)
                x = trials[0]["iterations"]
                ax.plot(x, np.maximum(median, 1e-30), label=name, color=colors[name])
                ax.fill_between(x, np.maximum(low, 1e-30), np.maximum(high, 1e-30), color=colors[name], alpha=0.16)
            ax.set_yscale("log")
            ax.grid(alpha=0.2)
            ax.set_ylabel(label)
            if row == 0:
                ax.set_title(f"A singular values: $10^{{{spectrum[0]:g}}}$ to $10^{{{spectrum[1]:g}}}$")
            if row == len(metrics) - 1:
                ax.set_xlabel("Optimizer steps")
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(output / "dynamics.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, len(spectra), figsize=(5 * len(spectra), 7), squeeze=False)
    for column, spectrum in enumerate(spectra):
        for row, (metric, label) in enumerate((("gradient_singular_values", "Gradient"), ("weight_singular_values", "Weight"))):
            ax = axes[row, column]
            for name in colors:
                trials = runs[(tuple(spectrum), name)]
                for index, style, stage in ((0, "--", "initial"), (-1, "-", "final")):
                    data = np.stack([trial[metric][index] for trial in trials])
                    median = np.median(data, axis=0)
                    ax.plot(np.arange(1, len(median) + 1), np.maximum(median, 1e-30),
                            color=colors[name], linestyle=style, label=f"{name} {stage}")
            ax.set_yscale("log")
            ax.grid(alpha=0.2)
            ax.set_ylabel(f"{label} singular value")
            ax.set_xlabel("Rank (descending)")
            if row == 0:
                ax.set_title(f"A spectrum $10^{{{spectrum[0]:g}}}$ to $10^{{{spectrum[1]:g}}}$")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "spectra.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, len(spectra), figsize=(5 * len(spectra), 7), squeeze=False)
    for column, spectrum in enumerate(spectra):
        for name in colors:
            trials = runs[(tuple(spectrum), name)]
            alignment = np.stack([trial["update_gradient_cosine"] for trial in trials])
            first = np.stack([np.cumsum(trial["first_order"]) for trial in trials])
            curvature = np.stack([np.cumsum(trial["curvature"]) for trial in trials])
            axes[0, column].plot(np.arange(1, alignment.shape[1] + 1), np.median(alignment, axis=0), color=colors[name], label=name)
            axes[1, column].plot(np.arange(1, first.shape[1] + 1), np.median(first, axis=0), color=colors[name], label=f"{name} first order")
            axes[1, column].plot(np.arange(1, curvature.shape[1] + 1), np.median(curvature, axis=0), color=colors[name], linestyle="--", label=f"{name} curvature")
        axes[0, column].set_title(f"A spectrum $10^{{{spectrum[0]:g}}}$ to $10^{{{spectrum[1]:g}}}$")
        axes[0, column].set_ylabel("Gradient / negated update cosine")
        axes[1, column].set_ylabel("Cumulative loss-decrease terms")
        for ax in axes[:, column]:
            ax.set_xlabel("Optimizer steps")
            ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    axes[1, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "update_dynamics.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--spectra", type=float, nargs=2, action="append", metavar=("START", "END"))
    parser.add_argument("--sample-every", type=int, default=10)
    parser.add_argument("--output", type=Path, default=ROOT / "stiefel_lingkai/results/preliminary")
    args = parser.parse_args()
    if args.n < 2 or args.steps < 1 or args.sample_every < 1:
        parser.error("n must be >= 2; steps and sample-every must be positive")
    if StiefelOptimizers.StiefelAdam is None:
        raise RuntimeError("StiefelAdam unavailable; set VAR_STIEFEL_PATH") from StiefelOptimizers.STIEFEL_IMPORT_ERROR
    torch.set_num_threads(1)
    spectra = args.spectra or [[0, 0], [0, 1], [0, -3]]
    hp = load_hyperparams()
    args.output.mkdir(parents=True, exist_ok=True)
    runs = {}
    summary = []
    for spectrum in spectra:
        for optimizer in OPTIMIZERS:
            trials = []
            for seed in args.seeds:
                trial = run_trial(optimizer, hp[optimizer.name], args.n, seed, spectrum, args.steps, args.sample_every)
                trials.append(trial)
                filename = f"spectrum_{spectrum[0]:g}_{spectrum[1]:g}_{optimizer.name}_seed_{seed}.npz"
                np.savez_compressed(args.output / filename, **trial)
                print(f"{spectrum} {optimizer.name} seed={seed}: loss={trial['loss'][-1]:.6g}, time={trial['elapsed_seconds']:.2f}s", flush=True)
            runs[(tuple(spectrum), optimizer.name)] = trials
            final = {metric: {"median": float(np.median([t[metric][-1] for t in trials])),
                              "min": float(np.min([t[metric][-1] for t in trials])),
                              "max": float(np.max([t[metric][-1] for t in trials]))}
                     for metric in ("loss", "gradient_norm", "gradient_top_sv", "weight_top_sv", "orthogonality", "weight_distance", "top_mode_energy", "bottom_mode_energy")}
            summary.append({"spectrum": spectrum, "optimizer": optimizer.name,
                            "hessian_max_eigenvalue_median": float(np.median([t["hessian_eigenvalues"][-1] for t in trials])),
                            "hessian_min_eigenvalue_median": float(np.median([t["hessian_eigenvalues"][0] for t in trials])),
                            "final": final})
    plot_results(runs, spectra, args.output)
    metadata = {"n": args.n, "steps": args.steps, "seeds": args.seeds, "spectra": spectra,
                "sample_every": args.sample_every, "dtype": "float32", "device": "cpu", "threads": 1,
                "torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version(),
                "stiefel_optimizer_path": StiefelOptimizers.VAR_STIEFEL_PATH, "hyperparameters": hp,
                "summary": summary}
    (args.output / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()