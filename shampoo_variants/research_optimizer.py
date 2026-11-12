import time

import torch
from torch.optim import Optimizer

from common.Grafting import AdagradGraft


def inverse_sqrt_newton(matrix, iterations):
    identity = torch.eye(matrix.shape[-1], device=matrix.device, dtype=matrix.dtype)
    scale = torch.linalg.matrix_norm(matrix, ord="fro").clamp_min(1e-30)
    value = matrix / scale
    inverse = identity.clone()
    for _ in range(iterations):
        correction = (3 * identity - inverse @ value) / 2
        value = value @ correction
        inverse = correction @ inverse
    return inverse / scale.sqrt()


def factor(matrix, method, iterations):
    identity = torch.eye(matrix.shape[-1], device=matrix.device, dtype=matrix.dtype)
    if method == "eigh":
        values, vectors = torch.linalg.eigh(matrix)
        return (vectors * values.clamp_min(1e-30).pow(-0.25)) @ vectors.T
    if method == "sci":
        values, vectors = torch.linalg.eigh(matrix)
        root = (vectors * values.clamp_min(1e-30).sqrt()) @ vectors.T
        lower = torch.linalg.cholesky(root)
        return torch.linalg.solve_triangular(lower, identity, upper=False)
    if method == "diagonal":
        return torch.diag(matrix.diagonal().clamp_min(1e-30).pow(-0.25))
    lower = torch.linalg.cholesky(matrix)
    if method == "csi":
        return inverse_sqrt_newton(lower, iterations)
    if method == "whiten":
        return torch.linalg.solve_triangular(lower, identity, upper=False)
    raise ValueError(f"Unknown factor method: {method}")


class ResearchShampoo(Optimizer):
    def __init__(self, params, lr, decay, method, frequency=1, iterations=20, epsilon=1e-3):
        super().__init__(params, {"lr": lr})
        self.decay = decay
        self.method = method
        self.frequency = frequency
        self.iterations = iterations
        self.epsilon = epsilon
        self.steps = 0
        self.factor_seconds = 0.0
        self.factor_calls = 0
        self.descent_fallbacks = 0
        for group in self.param_groups:
            for param in group["params"]:
                self.state[param]["left"] = torch.eye(param.shape[0], dtype=param.dtype, device=param.device)
                self.state[param]["right"] = torch.eye(param.shape[1], dtype=param.dtype, device=param.device)
                self.state[param]["graft"] = AdagradGraft(None, param)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for param in group["params"]:
                if param.grad is None:
                    continue
                grad = param.grad
                state = self.state[param]
                left, right = state["left"], state["right"]
                left.lerp_(grad @ grad.T, 1 - self.decay)
                right.lerp_(grad.T @ grad, 1 - self.decay)
                if self.steps % self.frequency == 0:
                    start = time.perf_counter()
                    for side, matrix in (("left", left), ("right", right)):
                        regularized = matrix + self.epsilon * torch.eye(matrix.shape[0], dtype=matrix.dtype, device=matrix.device)
                        method = "csi" if self.method == "csi_guard" else self.method
                        state[side + "_factor"] = factor(regularized, method, self.iterations)
                        self.factor_calls += 1
                    self.factor_seconds += time.perf_counter() - start
                update = state["left_factor"] @ grad @ state["right_factor"].T
                if self.method == "csi_guard" and torch.sum(grad * update) <= 0:
                    update = grad
                    self.descent_fallbacks += 1
                graft = state["graft"]
                graft.add_statistics(grad)
                graft_norm = torch.linalg.vector_norm(graft.precondition_gradient(grad))
                update_norm = torch.linalg.vector_norm(update)
                param.add_(update * (graft_norm / (update_norm + 1e-6)), alpha=-group["lr"])
        self.steps += 1