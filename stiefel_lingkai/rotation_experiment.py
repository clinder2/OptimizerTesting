#!/usr/bin/env python3
"""Compare paired optimizer trajectories as the quadratic target rotates."""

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

from stiefel_lingkai.compare_quadratic import OPTIMIZERS, StiefelOptimizers, load_hyperparams, run_trial


def plot_spectrum(runs, spectrum_index, spectrum, angles, seeds, output):
    metrics = (("loss", "Loss"), ("gradient_top_sv", "Gradient largest singular value"),
               ("orthogonality", r"$\|W^TW-I\|_F$"), ("weight_distance", r"$\|W-I\|_F$"))
    colors = {"MUON": "#d45b34", "STIEFEL_ADAM": "#166b78"}
    fig, axes = plt.subplots(len(metrics), len(angles), figsize=(4.5 * len(angles), 12), squeeze=False)
    for angle_index, angle in enumerate(angles):
        for row, (metric, label) in enumerate(metrics):
            ax = axes[row, angle_index]
            for name, color in colors.items():
                trials = [runs[(spectrum_index, angle_index, name, seed)] for seed in seeds]
                values = np.stack([trial[metric] for trial in trials])
                median = np.median(values, axis=0)
                lower, upper = np.quantile(values, [0.25, 0.75], axis=0)
                ax.plot(trials[0]["iterations"], np.maximum(median, 1e-30), color=color, label=name)
                ax.fill_between(trials[0]["iterations"], np.maximum(lower, 1e-30),
                                np.maximum(upper, 1e-30), color=color, alpha=0.16)
            ax.set_yscale("log")
            ax.set_ylabel(label)
            ax.grid(alpha=0.2)
            if row == 0:
                ax.set_title(f"phi = {angle / math.pi:.3g} pi")
            if row == len(metrics) - 1:
                ax.set_xlabel("Optimizer steps")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Target singular values $10^{{{spectrum[0]:g}}}$ to $10^{{{spectrum[1]:g}}}$")
    fig.tight_layout()
    fig.savefig(output / f"dynamics_spectrum_{spectrum_index}.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, len(angles), figsize=(4.5 * len(angles), 7), squeeze=False)
    for angle_index, angle in enumerate(angles):
        for row, (metric, label) in enumerate((("gradient_singular_values", "Gradient"),
                                                ("weight_singular_values", "Weight"))):
            ax = axes[row, angle_index]
            for name, color in colors.items():
                trials = [runs[(spectrum_index, angle_index, name, seed)] for seed in seeds]
                for position, style, stage in ((0, "--", "initial"), (-1, "-", "final")):
                    values = np.stack([trial[metric][position] for trial in trials])
                    median = np.median(values, axis=0)
                    ax.plot(np.arange(1, len(median) + 1), np.maximum(median, 1e-30),
                            color=color, linestyle=style, label=f"{name} {stage}")
            ax.set_yscale("log")
            ax.set_ylabel(f"{label} singular value")
            ax.set_xlabel("Rank (descending)")
            ax.grid(alpha=0.2)
            if row == 0:
                ax.set_title(f"phi = {angle / math.pi:.3g} pi")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Target singular values $10^{{{spectrum[0]:g}}}$ to $10^{{{spectrum[1]:g}}}$")
    fig.tight_layout()
    fig.savefig(output / f"spectra_spectrum_{spectrum_index}.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--spectra", type=float, nargs=2, action="append", metavar=("START", "END"))
    parser.add_argument("--angles", type=float, nargs="+", default=[0.0, math.pi / 8, math.pi / 4],
                        help="Rotation angles in radians")
    parser.add_argument("--sample-every", type=int, default=10)
    parser.add_argument("--output", type=Path, default=ROOT / "stiefel_lingkai/results/rotation")
    args = parser.parse_args()
    if args.n < 2 or args.steps < 1 or args.sample_every < 1:
        parser.error("n must be >= 2; steps and sample-every must be positive")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.angles)) != len(args.angles):
        parser.error("seeds and angles must be unique")
    if not all(math.isfinite(angle) for angle in args.angles):
        parser.error("angles must be finite")
    if StiefelOptimizers.StiefelAdam is None:
        raise RuntimeError("StiefelAdam unavailable; set VAR_STIEFEL_PATH") from StiefelOptimizers.STIEFEL_IMPORT_ERROR
    torch.set_num_threads(1)
    spectra = args.spectra or [[0, 1], [0, -3]]
    hp = load_hyperparams()
    args.output.mkdir(parents=True, exist_ok=True)
    runs = {}
    summary = []
    for spectrum_index, spectrum in enumerate(spectra):
        for angle_index, angle in enumerate(args.angles):
            for optimizer in OPTIMIZERS:
                for seed in args.seeds:
                    trial = run_trial(optimizer, hp[optimizer.name], args.n, seed, spectrum,
                                      args.steps, args.sample_every, phi=angle)
                    runs[(spectrum_index, angle_index, optimizer.name, seed)] = trial
                    filename = f"spectrum_{spectrum_index}_angle_{angle_index}_{optimizer.name}_seed_{seed}.npz"
                    np.savez_compressed(args.output / filename, phi=np.asarray(angle), spectrum=np.asarray(spectrum), seed=np.asarray(seed), **trial)
                    print(f"spectrum={spectrum} phi={angle:.6g} {optimizer.name} seed={seed} "
                          f"initial={trial['loss'][0]:.6g} final={trial['loss'][-1]:.6g} "
                          f"time={trial['elapsed_seconds']:.2f}s", flush=True)
                trials = [runs[(spectrum_index, angle_index, optimizer.name, seed)] for seed in args.seeds]
                metrics = ("loss", "gradient_norm", "gradient_top_sv", "weight_top_sv", "orthogonality",
                           "weight_distance", "top_mode_energy", "bottom_mode_energy")
                final = {metric: {"median": float(np.median([trial[metric][-1] for trial in trials])),
                                  "min": float(np.min([trial[metric][-1] for trial in trials])),
                                  "max": float(np.max([trial[metric][-1] for trial in trials]))} for metric in metrics}
                summary.append({"spectrum": spectrum, "phi": angle, "optimizer": optimizer.name,
                                "initial_loss_by_seed": [float(trial["loss"][0]) for trial in trials],
                                "final_loss_by_seed": [float(trial["loss"][-1]) for trial in trials],
                                "hessian_max_eigenvalue_median": float(np.median([trial["hessian_eigenvalues"][-1] for trial in trials])),
                                "hessian_min_eigenvalue_median": float(np.median([trial["hessian_eigenvalues"][0] for trial in trials])),
                                "final": final})
        plot_spectrum(runs, spectrum_index, spectrum, args.angles, args.seeds, args.output)
    metadata = {"n": args.n, "steps": args.steps, "seeds": args.seeds, "spectra": spectra,
                "angles_radians": args.angles, "sample_every": args.sample_every, "dtype": "float32",
                "device": "cpu", "threads": 1, "torch": torch.__version__, "numpy": np.__version__,
                "python": platform.python_version(), "stiefel_optimizer_path": StiefelOptimizers.VAR_STIEFEL_PATH,
                "hyperparameters": hp, "summary": summary}
    (args.output / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()