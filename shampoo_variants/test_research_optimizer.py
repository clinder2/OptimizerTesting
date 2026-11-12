import unittest

import torch

from shampoo_variants.research_optimizer import ResearchShampoo, factor


class ResearchOptimizerTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.matrix = torch.tensor([[4.0, 1.0], [1.0, 2.0]], dtype=torch.float64)
        self.identity = torch.eye(2, dtype=torch.float64)

    def test_factor_identities(self):
        inverse_fourth = factor(self.matrix, "eigh", 30)
        self.assertTrue(torch.allclose(inverse_fourth @ inverse_fourth @ self.matrix @ inverse_fourth @ inverse_fourth, self.identity, atol=1e-10))
        inverse_root = inverse_fourth @ inverse_fourth
        root = torch.linalg.inv(inverse_root)
        sci = factor(self.matrix, "sci", 30)
        self.assertTrue(torch.allclose(sci @ root @ sci.T, self.identity, atol=1e-10))
        csi = factor(self.matrix, "csi", 30)
        self.assertTrue(torch.allclose(csi @ csi @ torch.linalg.cholesky(self.matrix), self.identity, atol=1e-10))
        whiten = factor(self.matrix, "whiten", 30)
        self.assertTrue(torch.allclose(whiten @ self.matrix @ whiten.T, self.identity, atol=1e-10))

    def test_caching_and_parameter_updates(self):
        param = torch.nn.Parameter(torch.ones(2, 2, dtype=torch.float64))
        optimizer = ResearchShampoo([param], lr=0.1, decay=0.85, method="csi", frequency=5)
        for _ in range(6):
            param.grad = torch.ones_like(param)
            optimizer.step()
        self.assertEqual(optimizer.factor_calls, 4)
        self.assertTrue(torch.isfinite(param).all())
        self.assertFalse(torch.equal(param, torch.ones_like(param)))

    def test_guard_replaces_ascent_direction(self):
        param = torch.nn.Parameter(torch.zeros(2, 2, dtype=torch.float64))
        optimizer = ResearchShampoo([param], lr=0.1, decay=0.85, method="csi_guard", frequency=5)
        optimizer.steps = 1
        optimizer.state[param]["left_factor"] = -self.identity
        optimizer.state[param]["right_factor"] = self.identity
        param.grad = torch.ones_like(param)
        optimizer.step()
        self.assertEqual(optimizer.descent_fallbacks, 1)
        self.assertTrue((param < 0).all())


if __name__ == "__main__":
    unittest.main()