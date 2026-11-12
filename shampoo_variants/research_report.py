import csv
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from shampoo_variants.research_benchmark import OUT, VARIANTS, write_rows
from shampoo_variants.research_optimizer import factor


def load(name):
    with (OUT / name).open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["problem"], row["variant"])].append(row)
    summary = []
    for (problem, variant), group in groups.items():
        row = dict(problem=problem, variant=variant, seeds=len(group), lr=group[0]["lr"], decay=group[0]["decay"])
        for field in ("final_train_loss", "final_validation_loss", "test_loss", "test_accuracy", "elapsed_seconds",
                      "optimizer_seconds", "cpu_cores_average", "factor_seconds"):
            values = [float(item[field]) for item in group if item[field] and math.isfinite(float(item[field]))]
            if values:
                row[field + "_median"] = float(np.median(values))
                row[field + "_min"] = min(values)
                row[field + "_max"] = max(values)
        summary.append(row)
    write_rows(OUT / "summary.tsv", summary)
    return summary


def plot_curves(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["problem"], row["variant"], int(row["step"]))].append(row)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    colors = plt.get_cmap("tab20")
    for index, variant in enumerate(VARIANTS):
        for column, problem in enumerate(("quadratic", "mlp")):
            steps = sorted(key[2] for key in groups if key[:2] == (problem, variant))
            points = [groups[(problem, variant, step)] for step in steps]
            loss = [np.median([float(item["validation_loss"]) for item in group]) for group in points]
            elapsed = [np.median([float(item["elapsed_seconds"]) for item in group]) for group in points]
            axes[0, column].plot(steps, loss, color=colors(index), label=variant, linewidth=1.5)
            axes[1, column].plot(elapsed, loss, color=colors(index), linewidth=1.5)
    for column, name in enumerate(("Quadratic", "MLP")):
        axes[0, column].set_title(name + ": held-out loss by step" if column else name + ": loss by step")
        axes[1, column].set_title(name + ": loss by elapsed time")
        axes[0, column].set_xlabel("Step")
        axes[1, column].set_xlabel("Elapsed seconds, median across seeds")
        for axis in axes[:, column]:
            axis.set_ylabel("Loss, median across seeds")
            axis.set_yscale("log")
            axis.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.savefig(OUT / "loss_curves.png", dpi=150)
    plt.close(fig)


def plot_summary(summary):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    for column, problem in enumerate(("quadratic", "mlp")):
        rows = [row for row in summary if row["problem"] == problem]
        positions = np.arange(len(rows))
        axes[0, column].barh(positions, [row["elapsed_seconds_median"] for row in rows], color="#356a80", label="Full loop")
        axes[0, column].barh(positions, [row["optimizer_seconds_median"] for row in rows], color="#de7b49", label="Optimizer + bias SGD")
        axes[0, column].set_yticks(positions, [row["variant"] for row in rows], fontsize=8)
        axes[0, column].invert_yaxis()
        axes[0, column].set_title(problem + ": 100-step time")
        axes[0, column].set_xlabel("Seconds, median of three seeds")
        axes[0, column].legend(fontsize=8)
        axes[1, column].barh(positions, [row["cpu_cores_average_median"] for row in rows], color="#79975c")
        axes[1, column].set_yticks(positions, [row["variant"] for row in rows], fontsize=8)
        axes[1, column].invert_yaxis()
        axes[1, column].set_title(problem + ": CPU utilization")
        axes[1, column].set_xlabel("Process CPU seconds / wall seconds")
    fig.savefig(OUT / "time_resources.png", dpi=150)
    plt.close(fig)


def plot_profile(rows):
    categories = ("Matmul", "Cholesky", "Solve/inverse", "Eigendecomposition", "Other")
    groups = defaultdict(lambda: defaultdict(float))
    for row in rows:
        name = row["operator"].lower()
        if "cholesky" in name:
            category = "Cholesky"
        elif "solve" in name or "inverse" in name or "inv_ex" in name:
            category = "Solve/inverse"
        elif "eigh" in name:
            category = "Eigendecomposition"
        elif name in ("aten::mm", "aten::bmm", "aten::addmm"):
            category = "Matmul"
        else:
            category = "Other"
        key = (row["problem"], row["variant"], row["seed"])
        groups[key][category] += float(row["self_cpu_us"]) / (1000 * int(row["steps"]))
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    palette = ("#4b8da0", "#e4814e", "#baad59", "#7d9e67", "#b0a7a5")
    for column, problem in enumerate(("quadratic", "mlp")):
        left = np.zeros(len(VARIANTS))
        for category, color in zip(categories, palette):
            values = [np.median([groups[(problem, variant, seed)][category] for seed in ("10", "11", "12")]) for variant in VARIANTS]
            axes[column].barh(np.arange(len(VARIANTS)), values, left=left, label=category, color=color)
            left += values
        axes[column].set_yticks(np.arange(len(VARIANTS)), VARIANTS, fontsize=8)
        axes[column].invert_yaxis()
        axes[column].set_title(problem + ": profiler self CPU time")
        axes[column].set_xlabel("ms per step; profiler enabled")
    axes[1].legend(fontsize=8)
    fig.savefig(OUT / "operator_profile.png", dpi=150)
    plt.close(fig)


def plot_memory(rows):
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)
    for column, problem in enumerate(("quadratic", "mlp")):
        group = [row for row in rows if row["problem"] == problem]
        positions = np.arange(len(group))
        axes[column].barh(positions, [int(row["process_peak_rss_bytes"]) / 2**20 for row in group], color="#4b8da0", label="Peak RSS")
        axes[column].barh(positions, [int(row["peak_rss_increase_bytes"]) / 2**20 for row in group], color="#de7b49", label="Increase above import peak")
        axes[column].set_yticks(positions, [row["variant"] for row in group], fontsize=8)
        axes[column].invert_yaxis()
        axes[column].set_title(problem + ": fresh-process memory, seed 10")
        axes[column].set_xlabel("MiB (includes interpreter and libraries)")
    axes[1].legend(fontsize=8)
    fig.savefig(OUT / "memory.png", dpi=150)
    plt.close(fig)


def matrix_diagnostics():
    torch.manual_seed(100)
    torch.set_num_threads(1)
    rows = []
    size = 8
    basis = torch.linalg.qr(torch.randn(size, size, dtype=torch.float64))[0]
    identity = torch.eye(size, dtype=torch.float64)
    gradients = torch.randn(256, size, size, dtype=torch.float64)
    for condition in (1, 100, 10000, 1000000):
        matrix = basis @ torch.diag(torch.logspace(0, -math.log10(condition), size, dtype=torch.float64)) @ basis.T
        reference = factor(matrix, "eigh", 30)
        lower = torch.linalg.cholesky(matrix)
        for method in ("eigh", "sci", "csi", "whiten", "diagonal"):
            transform = factor(matrix, method, 12)
            updates = transform @ gradients @ transform.T
            cos = torch.sum(gradients * updates, dim=(-2, -1)) / (torch.linalg.vector_norm(gradients, dim=(-2, -1)) * torch.linalg.vector_norm(updates, dim=(-2, -1)))
            residual = torch.linalg.matrix_norm(transform @ transform @ lower - identity) / math.sqrt(size) if method == "csi" else float("nan")
            rows.append(dict(condition_number=condition, method=method, dtype="float64", iterations=12,
                             relative_to_symmetric_fourth_root=(torch.linalg.matrix_norm(transform-reference) / torch.linalg.matrix_norm(reference)).item(),
                             csi_inverse_root_residual=float(residual), min_update_cosine=cos.min().item(),
                             negative_cosine_fraction=(cos < 0).double().mean().item()))
    write_rows(OUT / "matrix_diagnostics.tsv", rows)


def main():
    summary = summarize(load("scale.tsv"))
    plot_curves(load("scale_curves.tsv"))
    plot_summary(summary)
    plot_profile(load("profile_operators.tsv"))
    plot_memory(load("memory.tsv"))
    matrix_diagnostics()
    print(f"Wrote plots and summaries to {OUT}")


if __name__ == "__main__":
    main()