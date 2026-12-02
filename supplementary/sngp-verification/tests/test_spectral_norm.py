"""CPU checks for dense spectral normalization; no optimizer or XRD training.

These checks establish local layer behavior and analytic norm convergence.
They do not establish full-encoder distance preservation or equivalence with
an external SNGP framework.
"""

from pathlib import Path
import sys
import unittest

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models import SpectralNorm  # noqa: E402


class SpectralNormTests(unittest.TestCase):
    def make_layer(self, bias=True):
        layer = nn.Linear(3, 3, bias=bias, dtype=torch.float64)
        with torch.no_grad():
            layer.weight.copy_(torch.diag(torch.tensor([7.0, 2.0, 0.5], dtype=torch.float64)))
            if bias:
                layer.bias.copy_(torch.tensor([0.3, -0.2, 0.7], dtype=torch.float64))
        wrapped = SpectralNorm(layer, power_iterations=1)
        with torch.no_grad():
            wrapped.u.copy_(F.normalize(torch.ones(3, dtype=torch.float64), dim=0))
        return wrapped

    def test_repeated_forward_does_not_mutate_weight_or_bias(self):
        wrapped = self.make_layer()
        weight = wrapped.layer.weight.detach().clone()
        bias = wrapped.layer.bias.detach().clone()
        inputs = torch.tensor([[1.0, 2.0, -1.0], [-0.5, 0.4, 0.2]], dtype=torch.float64)
        with torch.no_grad():
            for training in (True, False):
                wrapped.train(training)
                for _ in range(8):
                    self.assertTrue(torch.isfinite(wrapped(inputs)).all())
                    torch.testing.assert_close(wrapped.layer.weight, weight, rtol=0, atol=0)
                    torch.testing.assert_close(wrapped.layer.bias, bias, rtol=0, atol=0)

    def test_training_persists_power_vector_between_forwards(self):
        wrapped = self.make_layer(bias=False).train()
        expected = wrapped.u.detach().clone()
        initial = expected.clone()
        weight = wrapped.layer.weight.detach()
        with torch.no_grad():
            for _ in range(2):
                v = F.normalize(weight.t() @ expected, dim=0, eps=1e-12)
                expected = F.normalize(weight @ v, dim=0, eps=1e-12)
                wrapped(torch.eye(3, dtype=torch.float64))
                torch.testing.assert_close(wrapped.u, expected, rtol=1e-12, atol=1e-12)
        self.assertFalse(torch.equal(initial, wrapped.u))
        self.assertIn("u", dict(wrapped.named_buffers()))
        self.assertIn("u", wrapped.state_dict())

    def test_evaluation_preserves_power_vector_and_is_repeatable(self):
        wrapped = self.make_layer().eval()
        initial_u = wrapped.u.clone()
        inputs = torch.eye(3, dtype=torch.float64)
        with torch.no_grad():
            expected = wrapped(inputs)
            for _ in range(4):
                torch.testing.assert_close(wrapped(inputs), expected, rtol=0, atol=0)
                torch.testing.assert_close(wrapped.u, initial_u, rtol=0, atol=0)

    def test_power_iteration_converges_to_known_unit_spectral_norm(self):
        wrapped = self.make_layer(bias=False).train()
        inputs = torch.eye(3, dtype=torch.float64)
        with torch.no_grad():
            for _ in range(20):
                effective_weight = wrapped(inputs).t()
        expected = torch.diag(torch.tensor([1.0, 2.0 / 7.0, 0.5 / 7.0], dtype=torch.float64))
        torch.testing.assert_close(effective_weight, expected, rtol=1e-12, atol=1e-12)
        norm = torch.linalg.svdvals(effective_weight).max().item()
        self.assertAlmostEqual(norm, 1.0, places=12)
        self.assertAlmostEqual(wrapped.layer.weight[0, 0].item(), 7.0, places=12)

    def test_zero_weight_produces_finite_bias_output(self):
        wrapped = self.make_layer()
        with torch.no_grad():
            wrapped.layer.weight.zero_()
            inputs = torch.tensor([[1.0, 2.0, 3.0], [-3.0, 1.0, 0.5]], dtype=torch.float64)
            for training in (True, False):
                wrapped.train(training)
                output = wrapped(inputs)
                self.assertTrue(torch.isfinite(output).all())
                torch.testing.assert_close(output, wrapped.layer.bias.expand_as(output), rtol=0, atol=0)
                self.assertTrue(torch.isfinite(wrapped.u).all())


if __name__ == "__main__":
    unittest.main()
