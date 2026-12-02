"""Regression checks for SNGP covariance, prediction, and checkpoint refresh.

Run from this directory with: python -m unittest discover -s tests -v
"""

import contextlib
import copy
import io
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models import (  # noqa: E402
    CNNWithPlainHead,
    RandomFourierFeatures,
    SNGPHead,
    SNGPWithCNN,
    SpectralNorm,
    sngp_predictive_probs,
)
import training  # noqa: E402


class CountingDataset(Dataset):
    def __init__(self, values):
        self.values = values
        self.visits = []

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        self.visits.append(index)
        return self.values[index], torch.tensor(-1)


class TinySNGP(nn.Module):
    """Small trainable embedding using the actual RFF and GP implementations."""

    def __init__(self, ema_momentum=None):
        super().__init__()
        self.embedding = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.embedding.weight.copy_(torch.tensor([[1.0, 0.25], [-0.3, 0.7]]))
        self.rff = RandomFourierFeatures(2, 3, gamma=0.5)
        self.gp_head = SNGPHead(3, 2, ridge_penalty=2.0, ema_momentum=ema_momentum)
        self.feature_calls = []

    def features(self, inputs):
        self.feature_calls.append((self.training, torch.is_grad_enabled(), inputs.detach().clone()))
        return self.embedding(inputs)

    def forward(self, inputs):
        latent = self.rff(self.features(inputs))
        logits, std = self.gp_head(latent)
        return latent, logits, std


def loss_kwargs():
    return dict(
        lambda_target_supervised=1.0,
        lambda_mmd=0.0,
        lambda_classwise_mmd=0.0,
        lambda_pseudo=0.0,
        source_weight=1.0,
        use_pseudo_labels=False,
        use_classwise_mmd=False,
        pseudo_confidence_threshold=0.90,
        unlabeled_value=-1,
        num_classes=2,
    )


class SNGPHeadTests(unittest.TestCase):
    def test_default_precision_accumulates_all_samples_independent_of_batches(self):
        features = torch.tensor([[1.0, 2.0], [0.3, -0.8], [-1.1, 0.7], [2.0, 0.5]], dtype=torch.float64)
        whole = SNGPHead(2, 3, ridge_penalty=2.5).double()
        partitioned = SNGPHead(2, 3, ridge_penalty=2.5).double()
        whole.update_precision(features)
        for batch in features.split(1):
            partitioned.update_precision(batch)
        expected = 2.5 * torch.eye(2, dtype=features.dtype) + features.T @ features
        torch.testing.assert_close(whole.precision_matrix, expected)
        torch.testing.assert_close(partitioned.precision_matrix, expected)
        whole.reset_precision()
        torch.testing.assert_close(whole.precision_matrix, 2.5 * torch.eye(2, dtype=features.dtype))

    def test_ema_keeps_ridge_in_unobserved_directions_and_averages_batch_gram(self):
        head = SNGPHead(2, 3, ridge_penalty=2.0, ema_momentum=0.9).double()
        features = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
        for _ in range(1000):
            head.update_precision(features)
        torch.testing.assert_close(head.precision_matrix, torch.diag(torch.tensor([3.0, 2.0], dtype=torch.float64)))
        head.reset_precision()
        head.update_precision(features, accumulate=True)
        torch.testing.assert_close(head.precision_matrix, torch.diag(torch.tensor([4.0, 2.0], dtype=torch.float64)))

    def test_variance_matches_linear_solve_with_nonunit_ridge_and_double_dtype(self):
        head = SNGPHead(3, 2, ridge_penalty=3.0).double()
        observed = torch.tensor([[1.0, 0.2, -0.5], [0.7, 2.0, 0.3]], dtype=torch.float64)
        query = torch.tensor([[0.8, -0.1, 1.1], [0.2, 0.3, -0.4]], dtype=torch.float64)
        head.update_precision(observed)
        solved = torch.linalg.solve(head.precision_matrix, query.T).T
        expected_variance = 3.0 * (query * solved).sum(dim=1, keepdim=True)
        torch.testing.assert_close(head.predictive_variance(query), expected_variance, rtol=1e-10, atol=1e-12)
        logits, std = head(query)
        torch.testing.assert_close(logits, head.linear(query))
        torch.testing.assert_close(std.square(), expected_variance, rtol=1e-10, atol=1e-12)
        self.assertEqual(std.dtype, torch.float64)

    def test_seen_direction_has_lower_uncertainty_than_unseen_direction(self):
        head = SNGPHead(2, 2, ridge_penalty=2.0).double()
        head.update_precision(torch.tensor([[1.0, 0.0]], dtype=torch.float64).repeat(20, 1))
        variance = head.predictive_variance(torch.eye(2, dtype=torch.float64))
        self.assertLess(variance[0].item(), variance[1].item())
        self.assertAlmostEqual(variance[0].item(), 2.0 / 22.0)
        self.assertAlmostEqual(variance[1].item(), 1.0)

    def test_precision_updates_between_forwards_allow_uncertainty_backward(self):
        head = SNGPHead(3, 2).double()
        source = torch.tensor([[0.2, 0.3, 0.4]], dtype=torch.float64, requires_grad=True)
        target = torch.tensor([[0.9, 0.1, 0.7]], dtype=torch.float64, requires_grad=True)
        source_logits, source_std = head(source)
        head.update_precision(source.detach())
        target_logits, target_std = head(target)
        head.update_precision(target.detach())
        loss = source_logits.square().sum() + target_logits.square().sum() + source_std.sum() + target_std.sum()
        loss.backward()
        for features in (source, target):
            self.assertIsNotNone(features.grad)
            self.assertTrue(torch.isfinite(features.grad).all())
            self.assertGreater(features.grad.abs().sum().item(), 0.0)
        self.assertIsNone(head.precision_matrix.grad)

    def test_checkpoint_roundtrip_preserves_precision_and_predictive_std(self):
        head = SNGPHead(2, 3, ridge_penalty=2.0)
        inputs = torch.tensor([[1.0, 0.5], [-0.1, 0.8]])
        head.update_precision(inputs)
        checkpoint = io.BytesIO()
        torch.save(head.state_dict(), checkpoint)
        checkpoint.seek(0)
        restored = SNGPHead(2, 3, ridge_penalty=2.0)
        restored.load_state_dict(torch.load(checkpoint, weights_only=True))
        self.assertEqual(set(head.state_dict()), {"precision_matrix", "linear.weight"})
        for original, loaded in zip(head(inputs), restored(inputs)):
            torch.testing.assert_close(original, loaded)


class PredictiveProbabilityTests(unittest.TestCase):
    def test_mean_field_probabilities_are_deterministic_and_shrink_toward_uniform(self):
        logits = torch.tensor([[4.0, -2.0, 0.5], [-1.0, 3.0, 0.0]], dtype=torch.float64)
        zeros = torch.zeros(2, 1, dtype=torch.float64)
        baseline = sngp_predictive_probs(logits, zeros)
        torch.testing.assert_close(baseline, logits.softmax(dim=-1))
        std = torch.ones(2, 1, dtype=torch.float64) * 5.0
        probabilities = sngp_predictive_probs(logits, std)
        expected = (logits / torch.sqrt(1.0 + math.pi / 8.0 * std.square())).softmax(dim=-1)
        torch.testing.assert_close(probabilities, expected)
        self.assertTrue(torch.equal(probabilities, sngp_predictive_probs(logits, std)))
        self.assertTrue(torch.all(probabilities.max(dim=1).values < baseline.max(dim=1).values))
        very_uncertain = sngp_predictive_probs(logits, torch.full_like(std, 1e9))
        torch.testing.assert_close(very_uncertain, torch.full_like(logits, 1.0 / 3.0), atol=1e-8, rtol=0.0)


class PrecisionRefreshTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)

    def test_refresh_visits_every_dataset_sample_once_and_restores_train_mode(self):
        model = TinySNGP(ema_momentum=0.9)
        source_data = torch.tensor([[1.0, 0.0], [2.0, 1.0], [3.0, -1.0], [4.0, 2.0], [5.0, -2.0]])
        target_data = torch.tensor([[-1.0, 1.0], [-2.0, 3.0]])
        source = CountingDataset(source_data)
        target = CountingDataset(target_data)
        sampler = WeightedRandomSampler(torch.ones(5), num_samples=8, replacement=True)
        source_loader = DataLoader(source, batch_size=2, sampler=sampler, drop_last=True)
        target_loader = DataLoader(target, batch_size=3, drop_last=True)
        parameters_before = {name: param.detach().clone() for name, param in model.named_parameters()}
        model.gp_head.update_precision(torch.ones(3, 3))
        model.train()
        training.recompute_sngp_precision(model, [source_loader, target_loader], torch.device("cpu"))
        self.assertTrue(model.training)
        self.assertEqual(source.visits, list(range(len(source))))
        self.assertEqual(target.visits, list(range(len(target))))
        self.assertTrue(model.feature_calls)
        for is_training, has_grad, _ in model.feature_calls:
            self.assertFalse(is_training)
            self.assertFalse(has_grad)
        with torch.no_grad():
            features = model.rff(model.embedding(torch.cat([source_data, target_data])))
        expected = 2.0 * torch.eye(3) + features.T @ features
        torch.testing.assert_close(model.gp_head.precision_matrix, expected)
        for name, param in model.named_parameters():
            torch.testing.assert_close(param, parameters_before[name])

    def test_refresh_preserves_eval_mode(self):
        model = TinySNGP().eval()
        loader = DataLoader(TensorDataset(torch.ones(2, 2), torch.zeros(2, dtype=torch.long)), batch_size=1)
        training.recompute_sngp_precision(model, [loader], torch.device("cpu"))
        self.assertFalse(model.training)

    def test_validation_does_not_update_precision(self):
        model = TinySNGP()
        model.gp_head.update_precision(torch.tensor([[0.2, 0.4, 0.8]]))
        precision_before = model.gp_head.precision_matrix.clone()
        loader = DataLoader(TensorDataset(torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]), torch.tensor([0, 1, 0])), batch_size=2)
        value = training._run_validation_epoch(model, loader, None, nn.CrossEntropyLoss(), torch.device("cpu"), loss_kwargs())
        self.assertTrue(math.isfinite(value))
        torch.testing.assert_close(model.gp_head.precision_matrix, precision_before)

    def test_saved_precision_uses_restored_embedding_and_training_data_only(self):
        model = TinySNGP()
        source_data = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 2.0], [-1.0, 1.0], [2.0, -1.0]])
        target_data = torch.tensor([[2.0, 2.0], [0.5, -1.0]])
        source_loader = DataLoader(TensorDataset(source_data, torch.tensor([0, 1, 0, 1, 0])), batch_size=2, drop_last=True)
        target_loader = DataLoader(TensorDataset(target_data, torch.tensor([1, 0])), batch_size=2)
        val_data = torch.tensor([[20.0, -30.0], [-30.0, 20.0]])
        val_loader = DataLoader(TensorDataset(val_data, torch.tensor([0, 1])), batch_size=2)
        selected_state = {}
        validation_calls = []

        def controlled_validation(current_model, *args, **kwargs):
            validation_calls.append(current_model.embedding.weight.detach().clone())
            if not selected_state:
                selected_state.update(copy.deepcopy(current_model.state_dict()))
            return float(len(validation_calls))

        with tempfile.TemporaryDirectory() as temp_dir:
            destination = Path(temp_dir) / "sngp.pt"
            with mock.patch.object(training, "_run_validation_epoch", side_effect=controlled_validation), contextlib.redirect_stdout(io.StringIO()):
                training.train_domain_adapt_semi_supervised(
                    model, source_loader, target_loader,
                    torch.optim.SGD(model.parameters(), lr=0.15), nn.CrossEntropyLoss(), torch.device("cpu"),
                    num_epochs=3, lambda_mmd=0.0, lambda_classwise_mmd=0.0,
                    lambda_pseudo=0.0, use_pseudo_labels=False, use_classwise_mmd=False,
                    num_classes=2, val_source_loader=val_loader,
                    early_stop=True, patience=2, warmup_epochs=1, smooth_alpha=1.0,
                    save_model_path=str(destination),
                )
            saved = torch.load(destination, weights_only=True)
        self.assertEqual(len(validation_calls), 3)
        self.assertFalse(torch.equal(validation_calls[0], validation_calls[-1]))
        torch.testing.assert_close(model.embedding.weight, selected_state["embedding.weight"])
        with torch.no_grad():
            train_features = model.rff(model.embedding(torch.cat([source_data, target_data])))
            val_features = model.rff(model.embedding(val_data))
        expected = 2.0 * torch.eye(3) + train_features.T @ train_features
        torch.testing.assert_close(saved["gp_head.precision_matrix"], expected)
        torch.testing.assert_close(model.gp_head.precision_matrix, expected)
        self.assertFalse(torch.allclose(expected, expected + val_features.T @ val_features))


class ArchitectureTests(unittest.TestCase):
    def test_upstream_dimensions_and_spectral_norm_scope_are_preserved(self):
        with torch.device("meta"):
            model = SNGPWithCNN(input_channels=1, rff_dim=64, output_dim=3)
            baseline = CNNWithPlainHead(input_channels=1, output_dim=3)
            output = model.cnn.convds(torch.empty(1, 1, 256, 256, device="meta"))
        self.assertEqual(tuple(output.shape), (1, 96, 63, 63))
        self.assertEqual(tuple(model.cnn.reduce[1].weight.shape), (2048, 381024))
        self.assertEqual(tuple(model.fc1.layer.weight.shape), (512, 2048))
        self.assertEqual(tuple(model.fc2.layer.weight.shape), (256, 512))
        self.assertEqual(tuple(model.rff.W.shape), (256, 64))
        self.assertEqual(tuple(model.gp_head.linear.weight.shape), (3, 64))
        for architecture in (model, baseline):
            normalized = [name for name, module in architecture.named_modules() if isinstance(module, SpectralNorm)]
            self.assertEqual(normalized, ["fc1", "fc2"])
            self.assertIsInstance(architecture.cnn.reduce[1], nn.Linear)
            channels = [module.out_channels for module in architecture.cnn.convds if isinstance(module, nn.Conv2d)]
            self.assertEqual(channels, [32, 32, 64, 64, 96, 96])


if __name__ == "__main__":
    unittest.main()
