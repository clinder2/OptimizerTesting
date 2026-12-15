#!/usr/bin/env python3
"""One-step coordinate-equivariance probe; not the supplied 4000-step protocol."""

import json
import math
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from common.Base import StiefelOptimizers, VariationalStiefelAdam


def rotation(angle):
    result = torch.eye(4, dtype=torch.float64)
    for first, second in ((0, 2), (1, 3)):
        result[first, first] = result[second, second] = math.cos(angle)
        result[first, second] = -math.sin(angle)
        result[second, first] = math.sin(angle)
    return result


def step(target, initial, learning_rate):
    weight = torch.nn.Parameter(initial.clone())
    optimizer = VariationalStiefelAdam([weight], lr=learning_rate, betas=(0.9, 0.95),
                                       epsilon=1e-5, expm_method="ForwardEuler",
                                       inner_prod="Canonical", inner_iter=10)
    loss = ((target @ weight - target) ** 2).sum()
    loss.backward()
    gradient = weight.grad.detach().clone()
    optimizer.step()
    state = optimizer.state[weight]
    momentum = state["Y_buffer"][0].detach().clone()
    second_moment = state["p_Y_buffer"][0].detach().clone()
    normalized = (momentum / (1 - 0.9)) / (torch.sqrt(second_moment / (1 - 0.95)) + 1e-5)
    isotropic = (momentum / (1 - 0.9)) / (torch.sqrt(second_moment.mean() / (1 - 0.95)) + 1e-5)
    return {"weight": weight.detach().clone(), "loss": loss.item(), "gradient": gradient,
            "momentum": momentum, "second_moment": second_moment, "normalized": normalized,
            "isotropic_direction": isotropic}


def relative_difference(value, expected):
    return (torch.linalg.norm(value - expected) / torch.linalg.norm(expected)).item()


def main():
    torch.set_num_threads(1)
    if StiefelOptimizers.StiefelAdam is None:
        raise RuntimeError("StiefelAdam unavailable; set VAR_STIEFEL_PATH") from StiefelOptimizers.STIEFEL_IMPORT_ERROR
    target = torch.diag(torch.tensor([1.0, 1.0, 0.001, 0.001], dtype=torch.float64))
    generator = torch.tensor([[0.0, 1.0, 0.7, -0.3], [-1.0, 0.0, 0.4, 0.8],
                              [-0.7, -0.4, 0.0, 0.5], [0.3, -0.8, -0.5, 0.0]], dtype=torch.float64)
    initial = torch.matrix_exp(0.2 * generator)
    learning_rate = 0.03
    baseline = step(target, initial, learning_rate)
    baseline_update_norm = torch.linalg.norm(baseline["weight"] - initial)
    results = []
    for angle in (0.0, 1e-6, 1e-4):
        transform = rotation(angle)
        rotated_target = transform @ target @ transform.T
        rotated_initial = transform @ initial @ transform.T
        trial = step(rotated_target, rotated_initial, learning_rate)
        expected = {key: transform @ baseline[key] @ transform.T
                    for key in ("weight", "gradient", "momentum", "second_moment", "normalized", "isotropic_direction")}
        orthogonality = torch.linalg.norm(trial["weight"].T @ trial["weight"] - torch.eye(4, dtype=torch.float64)).item()
        results.append({"phi": angle, "initial_loss": trial["loss"],
                        "loss_relative_difference": abs(trial["loss"] - baseline["loss"]) / baseline["loss"],
                        "gradient_covariance_relative_defect": relative_difference(trial["gradient"], expected["gradient"]),
                        "first_moment_covariance_relative_defect": relative_difference(trial["momentum"], expected["momentum"]),
                        "second_moment_covariance_relative_defect": relative_difference(trial["second_moment"], expected["second_moment"]),
                        "normalized_direction_covariance_relative_defect": relative_difference(trial["normalized"], expected["normalized"]),
                        "isotropic_direction_covariance_relative_defect": relative_difference(trial["isotropic_direction"], expected["isotropic_direction"]),
                        "weight_covariance_defect": torch.linalg.norm(trial["weight"] - expected["weight"]).item(),
                        "weight_covariance_defect_over_update_norm": (torch.linalg.norm(trial["weight"] - expected["weight"]) / baseline_update_norm).item(),
                        "orthogonality_defect": orthogonality})
    result = {"kind": "one_step_coordinate_equivariance_diagnostic_not_protocol_reproduction",
              "dtype": "float64", "device": "cpu", "torch": torch.__version__, "numpy": np.__version__,
              "python": platform.python_version(), "optimizer_path": StiefelOptimizers.VAR_STIEFEL_PATH,
              "target_eigenvalues": [1, 1, 0.001, 0.001], "initial_matrix_generator_scale": 0.2,
              "learning_rate": learning_rate, "learning_rate_source": "previous quadratic sweep, not the unavailable protocol sequence",
              "betas": [0.9, 0.95], "epsilon": 1e-5, "inner_product": "Canonical",
              "expm_method": "ForwardEuler", "inner_iter": 10,
              "baseline_update_norm": baseline_update_norm.item(), "runs": results}
    output = ROOT / "stiefel_lingkai/results/coordinate_probe.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()