"""Continual SNGP regression: fixed stage embeddings and bounded replay.

Run from the model directory: python -m unittest discover -s tests -v
"""

import contextlib
import io
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest import mock

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import model_continual_learning as continual  # noqa: E402
from models import RandomFourierFeatures, SNGPHead  # noqa: E402


class TrackingHead(SNGPHead):
    def __init__(self):
        super().__init__(3, 3, ridge_penalty=2.0)
        self.updates = []
        self.reset_count = 0

    def update_precision(self, features, *, accumulate=False):
        self.updates.append((self.training, features.shape[0], accumulate))
        super().update_precision(features, accumulate=accumulate)

    def reset_precision(self):
        self.reset_count += 1
        super().reset_precision()


class TinyContinualSNGP(nn.Module):
    """Trainable small embedding using the production RFF and GP head."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Linear(2, 2)
        self.rff = RandomFourierFeatures(2, 3, gamma=0.5)
        self.gp_head = TrackingHead()

    def features(self, inputs):
        return torch.tanh(self.embedding(inputs))

    def forward(self, inputs):
        latent = self.rff(self.features(inputs))
        logits, std = self.gp_head(latent)
        return latent, logits, std


class ContinualPrecisionTests(unittest.TestCase):
    def setUp(self):
        self.random_state = random.getstate()
        self.torch_state = torch.get_rng_state()
        self.num_threads = torch.get_num_threads()
        random.seed(19)
        torch.manual_seed(19)
        torch.set_num_threads(1)

    def tearDown(self):
        random.setstate(self.random_state)
        torch.set_rng_state(self.torch_state)
        torch.set_num_threads(self.num_threads)

    def test_stage_checkpoints_use_final_embeddings_and_bounded_prior_replay_once(self):
        source_x = [
            torch.tensor([[1., 0.], [0., 1.], [1., 1.], [-1., 0.], [0., -1.]]),
            torch.tensor([[2., 0.], [0., 2.], [2., 2.], [-2., 0.]]),
        ]
        target_x = [
            torch.tensor([[0.8, 0.1], [0.1, 0.8], [0.7, 0.7]]),
            torch.tensor([[1.8, 0.2], [0.2, 1.8], [1.7, 1.7], [-1.8, 0.2], [0.2, -1.8]]),
        ]
        source_y = [torch.tensor([0, 1, 2, 0, 1]), torch.tensor([0, 1, 2, 0])]
        target_y = [torch.tensor([0, -1, -1]), torch.tensor([0, -1, -1, -1, 1])]

        def loader(inputs, labels):
            # Final precision must include tails omitted by optimization batches.
            return DataLoader(TensorDataset(inputs, labels), batch_size=2, shuffle=True, drop_last=True)

        sequence = [
            {"source": loader(source_x[i], source_y[i]), "target": loader(target_x[i], target_y[i])}
            for i in range(2)
        ]
        source_memories, target_memories, refresh_counts = [], [], []
        source_refresh = continual._refresh_source_replay
        target_refresh = continual._refresh_target_replay
        recompute = continual.recompute_sngp_precision

        def record_source_refresh(current_loader, buffer, per_stage_total):
            source_refresh(current_loader, buffer, per_stage_total)
            source_memories.append(torch.stack([x for x, _ in buffer.buffer]))

        def record_target_refresh(current_loader, buffer, per_stage_total, unlabeled_value):
            target_refresh(current_loader, buffer, per_stage_total, unlabeled_value)
            target_memories.append(torch.stack([x for x, _ in buffer.buffer]))

        def record_recompute(model, loaders, device):
            count = recompute(model, loaders, device)
            refresh_counts.append(count)
            return count

        with tempfile.TemporaryDirectory(prefix="sngp-continual-test-") as tmp:
            save_prefix = str(Path(tmp) / "tiny")
            logs = io.StringIO()
            # Only plotting/clustering/reporting are replaced. Training losses,
            # optimizer, memory refresh, teacher update and saves run unchanged.
            with (
                mock.patch.object(continual, "_quick_accuracy", return_value=1.0),
                mock.patch.object(continual, "_latent_quality", return_value=(0.0, 0.0)),
                mock.patch.object(continual, "plot_stage_latents"),
                mock.patch.object(continual, "_refresh_source_replay", side_effect=record_source_refresh),
                mock.patch.object(continual, "_refresh_target_replay", side_effect=record_target_refresh),
                mock.patch.object(continual, "recompute_sngp_precision", side_effect=record_recompute),
                contextlib.redirect_stdout(logs),
            ):
                student, teacher, results = continual.train_continual(
                    TinyContinualSNGP(), sequence, sequence, sequence, torch.device("cpu"),
                    num_epochs=2, lr=0.02, replay_buffer_size=2,
                    buffer_add_per_stage=3, replay_sample_per_class=16,
                    # Restore the first epoch at each stage, so rebuilding must
                    # happen after selecting weights rather than before it.
                    early_stop=True, min_delta=1e9, patience=1, warmup_epochs=1,
                    save_prefix=save_prefix,
                )
            self.assertEqual(len(results), 2)
            self.assertEqual(logs.getvalue().count("Restored best model weights for this stage."), 2)
            self.assertEqual(len(source_memories[0]), 2)
            self.assertEqual(len(target_memories[0]), 2)
            # Stage 2 uses its 9 inputs plus 4 retained inputs from stage 1.
            # Neither full historical datasets nor new current replay is added.
            self.assertEqual(refresh_counts, [8, 13])
            for stage in range(2):
                stage_model = TinyContinualSNGP()
                state = torch.load(f"{save_prefix}_stage{stage + 1}.pth", map_location="cpu", weights_only=True)
                stage_model.load_state_dict(state)
                stage_model.eval()
                inputs = [source_x[stage], target_x[stage]]
                if stage > 0:
                    inputs.extend([source_memories[stage - 1], target_memories[stage - 1]])
                with torch.no_grad():
                    phi = stage_model.rff(stage_model.features(torch.cat(inputs)))
                    expected = 2.0 * torch.eye(3) + phi.T @ phi
                torch.testing.assert_close(state["gp_head.precision_matrix"], expected, rtol=2e-6, atol=2e-6)
            for key, value in student.state_dict().items():
                torch.testing.assert_close(teacher.state_dict()[key], value, rtol=0, atol=0)
            # Two epochs per stage plus one final frozen reset per stage.
            self.assertEqual(student.gp_head.reset_count, 6)
            training_updates = [update for update in student.gp_head.updates if update[0]]
            # Stage 1: 2 domains x 2 iterations x 2 epochs. Stage 2 additionally
            # has source and target replay, with source shared by RCE and KD.
            self.assertEqual(len(training_updates), 8 + 16)
            self.assertTrue(all(size == 2 and not accumulate for _, size, accumulate in training_updates))


if __name__ == "__main__":
    unittest.main()
