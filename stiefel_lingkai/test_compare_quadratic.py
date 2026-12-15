import math
import unittest

import numpy as np
import torch

from stiefel_lingkai.compare_quadratic import OPTS, StiefelOptimizers, load_hyperparams, run_trial
from common.TrainingScripts import make_target_param
from stiefel_lingkai.coordinate_probe import relative_difference, rotation, step
from stiefel_lingkai.moment_rotation import compare_to_baseline, problem, run_trajectory


class TargetRotationTest(unittest.TestCase):
    def test_repeated_spectrum_requires_cross_eigenspace_rotation(self):
        target = torch.diag(torch.tensor([1, 1, 0.001, 0.001], dtype=torch.float64))
        angle = 1e-4
        adjacent = torch.eye(4, dtype=torch.float64)
        for first in (0, 2):
            adjacent[first, first] = adjacent[first + 1, first + 1] = math.cos(angle)
            adjacent[first, first + 1] = -math.sin(angle)
            adjacent[first + 1, first] = math.sin(angle)
        cross = rotation(angle)
        self.assertLess(torch.linalg.norm(adjacent @ target @ adjacent.T - target), 1e-15)
        self.assertGreater(torch.linalg.norm(cross @ target @ cross.T - target), 1e-4)

    def test_rotation_and_hessian_for_even_and_odd_sizes(self):
        torch.set_num_threads(1)
        angle = math.pi / 4
        for n in (2, 5, 8):
            target = make_target_param(n, 3, [0, -2]).detach()
            zero = make_target_param(n, 3, [0, -2], phi=0).detach()
            rotated = make_target_param(n, 3, [0, -2], phi=angle).detach()
            rotation = torch.eye(n)
            for index in range(0, n - 1, 2):
                rotation[index, index] = math.cos(angle)
                rotation[index + 1, index + 1] = math.cos(angle)
                rotation[index, index + 1] = -math.sin(angle)
                rotation[index + 1, index] = math.sin(angle)
            torch.testing.assert_close(zero, target, atol=0, rtol=0)
            torch.testing.assert_close(rotated, rotation @ target @ rotation.T, atol=5e-7, rtol=1e-5)
            torch.testing.assert_close(torch.linalg.svdvals(rotated), torch.linalg.svdvals(target), atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(rotated.T @ rotated, rotation @ (target.T @ target) @ rotation.T, atol=5e-7, rtol=1e-5)
            if n % 2 == 0:
                vectors = torch.linalg.eigh(target.T @ target).eigenvectors
                cosines = torch.sum(vectors * (rotation @ vectors), dim=0)
                torch.testing.assert_close(cosines, torch.full((n,), math.cos(angle)), atol=1e-6, rtol=1e-6)
            identity_shift = make_target_param(n, 3, [0, -2], eye=True, phi=angle).detach()
            torch.testing.assert_close(identity_shift, rotated + torch.eye(n))


@unittest.skipIf(StiefelOptimizers.StiefelAdam is None, "external StiefelAdam is unavailable")
class QuadraticComparisonTest(unittest.TestCase):
    def test_paired_runs_and_loss_decomposition(self):
        torch.set_num_threads(1)
        hp = load_hyperparams()
        muon = run_trial(OPTS.MUON, hp["MUON"], 8, 3, [0, -2], 12, 5)
        adam = run_trial(OPTS.STIEFEL_ADAM, hp["STIEFEL_ADAM"], 8, 3, [0, -2], 12, 5)
        np.testing.assert_array_equal(muon["iterations"], [0, 5, 10, 12])
        np.testing.assert_allclose(muon["loss"][0], adam["loss"][0], rtol=0, atol=0)
        np.testing.assert_allclose(muon["hessian_eigenvalues"], adam["hessian_eigenvalues"])
        for trial in (muon, adam):
            self.assertEqual(trial["gradient_singular_values"].shape, (4, 8))
            self.assertEqual(trial["weight_singular_values"].shape, (4, 8))
            self.assertEqual(len(trial["actual_decrease"]), 12)
            self.assertTrue(np.isfinite(trial["loss"]).all())
            np.testing.assert_allclose(trial["first_order"] - trial["curvature"],
                                       trial["actual_decrease"], atol=2e-5, rtol=2e-4)
        self.assertLess(adam["orthogonality"].max(), 1e-4)

    def test_rotated_target_is_paired(self):
        torch.set_num_threads(1)
        hp = load_hyperparams()
        muon = run_trial(OPTS.MUON, hp["MUON"], 8, 3, [0, -2], 12, 5, phi=math.pi / 4)
        adam = run_trial(OPTS.STIEFEL_ADAM, hp["STIEFEL_ADAM"], 8, 3, [0, -2], 12, 5, phi=math.pi / 4)
        np.testing.assert_equal(muon["loss"][0], adam["loss"][0])
        np.testing.assert_allclose(muon["hessian_eigenvalues"], adam["hessian_eigenvalues"])

    def test_elementwise_adaptation_breaks_coordinate_covariance(self):
        torch.set_num_threads(1)
        target = torch.diag(torch.tensor([1, 1, 0.001, 0.001], dtype=torch.float64))
        generator = torch.tensor([[0.0, 1.0, 0.7, -0.3], [-1.0, 0.0, 0.4, 0.8],
                                  [-0.7, -0.4, 0.0, 0.5], [0.3, -0.8, -0.5, 0.0]], dtype=torch.float64)
        initial = torch.matrix_exp(0.2 * generator)
        transform = rotation(1e-4)
        base = step(target, initial, 0.03)
        rotated = step(transform @ target @ transform.T, transform @ initial @ transform.T, 0.03)
        expected = lambda key: transform @ base[key] @ transform.T
        self.assertAlmostEqual(base["loss"], rotated["loss"], places=14)
        self.assertLess(relative_difference(rotated["gradient"], expected("gradient")), 1e-12)
        self.assertLess(relative_difference(rotated["momentum"], expected("momentum")), 1e-12)
        self.assertLess(relative_difference(rotated["isotropic_direction"], expected("isotropic_direction")), 1e-12)
        self.assertGreater(relative_difference(rotated["normalized"], expected("normalized")), 1e-3)
        self.assertLess(torch.linalg.norm(rotated["weight"].T @ rotated["weight"] - torch.eye(4)), 1e-12)

    def test_moment_trajectory_matches_one_step_probe(self):
        torch.set_num_threads(1)
        rates = np.array([0.03, 0.02])
        target, initial = problem()
        direct = step(target, initial, rates[0])
        base = run_trajectory(0.0, False, rates)
        fixed = run_trajectory(1e-4, False, rates)
        coordinate = run_trajectory(1e-4, True, rates)
        np.testing.assert_array_equal(base["initial"], fixed["initial"])
        np.testing.assert_array_equal(base["learning_rates"], coordinate["learning_rates"])
        np.testing.assert_allclose(base["weight"][1], direct["weight"].numpy(), atol=0, rtol=0)
        np.testing.assert_allclose(base["second_moment"][1], direct["second_moment"].numpy(), atol=0, rtol=0)
        self.assertAlmostEqual(base["loss"][0], coordinate["loss"][0], places=14)
        relative, absolute, deviation = compare_to_baseline(coordinate, base, 1e-4, True)
        self.assertGreater(relative[1], 0)
        self.assertGreater(absolute[1], 0)
        self.assertGreater(deviation[1], 0)


if __name__ == "__main__":
    unittest.main()