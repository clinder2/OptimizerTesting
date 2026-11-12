import argparse
import csv
import itertools
import json
import math
import multiprocessing
import os
import platform
import resource
import sys
import time
from collections import defaultdict
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.model import MLP, MatrixSimple
from shampoo_variants.SCIShampoo import SCIShampoo
from shampoo_variants.StackedShampoo import StackedShampoo
from shampoo_variants.WhiteningShampoo import WhiteningShampoo
from shampoo_variants.research_optimizer import ResearchShampoo


VARIANTS = ("stacked", "stacked_chol", "sci_original", "sci_decay_fixed", "whitening_original",
            "eigh", "sci_exact", "csi", "csi_cached", "csi_guard", "whiten_solve", "diagonal")
OUT = ROOT / "shampoo_variants" / "results" / "controlled"


def write_rows(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def data(seed, samples, width):
    generator = torch.Generator().manual_seed(seed)
    half = samples // 2
    inputs = torch.cat((2 * torch.rand(half, width, generator=generator) - 1,
                        torch.randn(half, width, generator=generator)))
    labels = torch.cat((torch.zeros(half, 1), torch.ones(half, 1)))
    return inputs, labels


def problem(name, size, samples, seed):
    torch.manual_seed(seed)
    if name == "quadratic":
        generator = torch.Generator().manual_seed(seed + 5000)
        left = torch.linalg.qr(torch.randn(size, size, generator=generator))[0]
        right = torch.linalg.qr(torch.randn(size, size, generator=generator))[0]
        target = left @ torch.diag(torch.logspace(0, -3, size)) @ right
        model = MatrixSimple(target, seed)
        return model, None, None, None
    model = MLP(size, 1)
    train = data(seed + 10000, samples, size)
    validation = data(seed + 20000, samples, size)
    test = data(seed + 30000, samples, size)
    return model, train, validation, test


def make_optimizer(variant, matrices, lr, decay, power_iters):
    if variant in ("stacked", "stacked_chol"):
        groups = defaultdict(list)
        for param in matrices:
            groups[tuple(param.shape)].append(param)
        params = [{"params": group, "lr": lr, "beta2": 1 - decay} for group in groups.values()]
        return StackedShampoo(params, grafting=True, chol=variant == "stacked_chol", numIters=power_iters)
    if variant in ("sci_original", "sci_decay_fixed"):
        optimizer = SCIShampoo(lr, matrices, decay)
        if variant == "sci_decay_fixed":
            optimizer.beta2 = decay
        return optimizer
    if variant == "whitening_original":
        return WhiteningShampoo(matrices, lr, beta2=decay)
    method = {"sci_exact": "sci", "csi_cached": "csi", "whiten_solve": "whiten"}.get(variant, variant)
    return ResearchShampoo(matrices, lr, decay, method, frequency=5 if variant in ("csi_cached", "csi_guard") else 1,
                           iterations=power_iters)


def measure(model, name, dataset):
    if name == "quadratic":
        return model()[1], None
    inputs, labels = dataset
    logits = model(inputs)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
    accuracy = ((logits >= 0) == labels.bool()).float().mean()
    return loss, accuracy


def run(config, capture_profile=False):
    name = config["problem"]
    model, train, validation, test = problem(name, config["size"], config["samples"], config["seed"])
    matrices = [param for param in model.parameters() if param.ndim == 2]
    vectors = [param for param in model.parameters() if param.ndim == 1]
    optimizer = make_optimizer(config["variant"], matrices, config["lr"], config["decay"], config["power_iters"])
    vector_optimizer = torch.optim.SGD(vectors, lr=config["lr"]) if vectors else None
    trajectory = []
    start = time.perf_counter()
    cpu_start = time.process_time()
    optimizer_seconds = 0.0
    status = "ok"
    error = ""
    total_failures = 0
    profiler = profile(activities=[ProfilerActivity.CPU], profile_memory=True) if capture_profile else None
    if profiler:
        profiler.__enter__()
    try:
        for step in range(config["steps"]):
            loss, _ = measure(model, name, train)
            if not torch.isfinite(loss):
                status = "nonfinite"
                break
            loss.backward()
            step_start = time.perf_counter()
            optimizer.step()
            if vector_optimizer:
                vector_optimizer.step()
            optimizer_seconds += time.perf_counter() - step_start
            total_failures += getattr(optimizer, "fails", 0) if config["variant"].startswith("stacked") else 0
            optimizer.zero_grad(set_to_none=True)
            if vector_optimizer:
                vector_optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                train_loss, _ = measure(model, name, train)
                val_loss, val_accuracy = measure(model, name, validation if validation else train)
            trajectory.append({**config, "step": step + 1, "elapsed_seconds": time.perf_counter() - start,
                               "train_loss": train_loss.item(), "validation_loss": val_loss.item(),
                               "validation_accuracy": val_accuracy.item() if val_accuracy is not None else ""})
            if not math.isfinite(trajectory[-1]["validation_loss"]):
                status = "nonfinite"
                break
    except (RuntimeError, ValueError, AssertionError) as exc:
        status, error = "error", str(exc)
    finally:
        if profiler:
            profiler.__exit__(None, None, None)
    elapsed = time.perf_counter() - start
    cpu = time.process_time() - cpu_start
    with torch.no_grad():
        test_loss, test_accuracy = measure(model, name, test if test else train)
    result = {**config, "status": status, "error": error, "completed_steps": len(trajectory),
              "effective_decay": 0.85 if config["variant"] == "sci_original" else config["decay"],
              "implementation_factor_iterations": 10 if config["variant"].startswith("sci_") and config["variant"] != "sci_exact" else config["power_iters"],
              "elapsed_seconds": elapsed, "optimizer_seconds": optimizer_seconds,
              "cpu_seconds": cpu, "cpu_cores_average": cpu / elapsed,
              "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              "factor_seconds": getattr(optimizer, "factor_seconds", ""),
              "factor_calls": getattr(optimizer, "factor_calls", ""),
              "descent_fallbacks": getattr(optimizer, "descent_fallbacks", ""),
              "cholesky_failures": total_failures if config["variant"].startswith("stacked") else getattr(optimizer, "fails", ""),
              "final_train_loss": trajectory[-1]["train_loss"] if trajectory else "",
              "final_validation_loss": trajectory[-1]["validation_loss"] if trajectory else "",
              "test_loss": test_loss.item(), "test_accuracy": test_accuracy.item() if test_accuracy is not None else ""}
    events = []
    if profiler:
        for event in profiler.key_averages():
            events.append({**config, "operator": event.key, "calls": event.count,
                           "cpu_total_us": event.cpu_time_total, "self_cpu_us": event.self_cpu_time_total,
                           "self_cpu_memory_bytes": event.self_cpu_memory_usage})
    return result, trajectory, events


def configs(phase, best, quick):
    problems = ("quadratic", "mlp")
    for name in problems:
        for variant in VARIANTS:
            if phase == "sweep":
                for lr, decay, seed in itertools.product((0.03, 0.15, 0.6), (0.85, 0.95), (0, 1)):
                    yield dict(phase=phase, problem=name, variant=variant, lr=lr, decay=decay, seed=seed,
                               size=12 if name == "quadratic" else 8, samples=128,
                               steps=8 if quick else 30, power_iters=12, threads=1)
            elif phase == "sensitivity":
                if variant not in ("whitening_original", "whiten_solve"):
                    continue
                for lr, decay, seed in itertools.product((0.03, 0.15, 0.6), (0.85, 0.95), (10, 11, 12)):
                    yield dict(phase=phase, problem=name, variant=variant, lr=lr, decay=decay, seed=seed,
                               size=32 if name == "quadratic" else 16, samples=512,
                               steps=4 if quick else 100, power_iters=12, threads=1)
            else:
                choice = best[(name, variant)]
                for seed in ((10,) if quick or phase == "memory" else (10, 11, 12)):
                    yield dict(phase=phase, problem=name, variant=variant, lr=float(choice["lr"]),
                               decay=float(choice["decay"]), seed=seed,
                               size=32 if name == "quadratic" else 16, samples=512,
                               steps=(4 if quick else (10 if phase == "profile" else 100)), power_iters=12, threads=1)


def select_best(rows):
    grouped = defaultdict(list)
    for row in rows:
        if row["status"] == "ok" and math.isfinite(float(row["final_validation_loss"])):
            grouped[(row["problem"], row["variant"], float(row["lr"]), float(row["decay"]))].append(float(row["final_validation_loss"]))
    best = {}
    for (name, variant, lr, decay), losses in grouped.items():
        if len(losses) != 2:
            continue
        mean = float(np.mean(losses))
        if (name, variant) not in best or mean < best[(name, variant)]["mean_validation_loss"]:
            best[(name, variant)] = dict(problem=name, variant=variant, lr=lr, decay=decay,
                                         mean_validation_loss=mean, seeds=len(losses))
    return best


def memory_worker(config, connection):
    torch.set_num_threads(1)
    baseline = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result, _, _ = run(config)
    result["baseline_peak_rss_bytes"] = baseline
    result["peak_rss_increase_bytes"] = max(0, result["process_peak_rss_bytes"] - baseline)
    connection.send(result)
    connection.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("sweep", "scale", "profile", "memory", "sensitivity"))
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    metadata = {"python": sys.version, "torch": torch.__version__, "numpy": np.__version__,
                "platform": platform.platform(), "processor": platform.processor(), "device": "cpu",
                "torch_threads": torch.get_num_threads(), "native_thread_limits": {key: os.environ[key] for key in
                    ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
                "rss_units": "bytes on macOS, KiB on Linux"}
    (OUT / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    best = {}
    if args.phase != "sweep":
        with (OUT / "best.tsv").open() as handle:
            best = {(row["problem"], row["variant"]): row for row in csv.DictReader(handle, delimiter="\t")}
    results, curves, events = [], [], []
    for config in configs(args.phase, best, args.quick):
        if args.phase == "memory":
            context = multiprocessing.get_context("spawn")
            receiver, sender = context.Pipe(duplex=False)
            process = context.Process(target=memory_worker, args=(config, sender))
            process.start()
            sender.close()
            try:
                result = receiver.recv()
            finally:
                receiver.close()
                process.join()
            if process.exitcode != 0:
                raise RuntimeError(f"Memory worker failed: {process.exitcode}")
            curve, profile_events = [], []
        else:
            result, curve, profile_events = run(config, capture_profile=args.phase == "profile")
        results.append(result)
        curves.extend(curve)
        events.extend(profile_events)
        print(f"{args.phase} {config['problem']} {config['variant']} seed={config['seed']} lr={config['lr']} decay={config['decay']}: {result['status']} loss={result['final_validation_loss']} sec={result['elapsed_seconds']:.3f}", flush=True)
        write_rows(OUT / f"{args.phase}.tsv", results)
        write_rows(OUT / f"{args.phase}_curves.tsv", curves)
        if events:
            write_rows(OUT / "profile_operators.tsv", events)
    if args.phase == "sweep":
        best = select_best(results)
        write_rows(OUT / "best.tsv", list(best.values()))
        missing = [(name, variant) for name in ("quadratic", "mlp") for variant in VARIANTS if (name, variant) not in best]
        if missing:
            raise RuntimeError(f"No successful two-seed configuration for: {missing}")


if __name__ == "__main__":
    main()