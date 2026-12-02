"""Small synthetic fixtures using the included production RFF and GP head."""

import torch
from torch import nn
from torch.utils.data import Dataset

from models import RandomFourierFeatures, SNGPHead


class TinySNGP(nn.Module):
    """The same tiny architecture used by the original regression tests."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.embedding.weight.copy_(torch.tensor([[1.0, 0.25], [-0.3, 0.7]]))
        self.rff = RandomFourierFeatures(2, 3, gamma=0.5)
        self.gp_head = SNGPHead(3, 2, ridge_penalty=2.0)
        self.feature_calls = []

    def features(self, inputs):
        self.feature_calls.append(
            (self.training, torch.is_grad_enabled(), inputs.detach().clone())
        )
        return self.embedding(inputs)

    def forward(self, inputs):
        features = self.rff(self.features(inputs))
        logits, standard_deviation = self.gp_head(features)
        return features, logits, standard_deviation


class AuditDataset(Dataset):
    """Track visits separately for training, validation, and test inputs."""

    def __init__(self, values, role):
        self.values = torch.tensor(values, dtype=torch.float64)
        self.labels = torch.arange(len(values), dtype=torch.long) % 2
        self.ids = [f"{role}_{index}" for index in range(len(values))]
        self.visits = []
        self.role = role

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        self.visits.append(index)
        return self.values[index], self.labels[index]


def validation_loss_options():
    return {
        "lambda_target_supervised": 1.0,
        "lambda_mmd": 0.0,
        "lambda_classwise_mmd": 0.0,
        "lambda_pseudo": 0.0,
        "source_weight": 1.0,
        "use_pseudo_labels": False,
        "use_classwise_mmd": False,
        "pseudo_confidence_threshold": 0.9,
        "unlabeled_value": -1,
        "num_classes": 2,
    }
