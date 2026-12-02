"""Measured checks against analytic or independently constructed references."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

import evaluation
import training
from models import SNGPHead, SpectralNorm
from .fixtures import AuditDataset, TinySNGP, validation_loss_options


def maximum_difference(first, second):
    return float((first - second).abs().max().item())


def parameter_difference(model, reference):
    return max(
        maximum_difference(parameter.detach(), reference[name])
        for name, parameter in model.named_parameters()
    )


class Recorder:
    """Retain measured values, tolerances, and explicit pass/fail outcomes."""

    def __init__(self):
        self.rows = []
        self.details = {}

    def check(self, name, observed, reference, tolerance):
        observed, reference = float(observed), float(reference)
        error = abs(observed - reference)
        passed = bool(np.isfinite(observed) and error <= tolerance)
        self.rows.append({
            "check": name,
            "observed": observed,
            "reference": reference,
            "absolute_error": error,
            "absolute_tolerance": tolerance,
            "status": "PASS" if passed else "FAIL",
        })
        print(
            f"{'PASS' if passed else 'FAIL'}: {name}; "
            f"observed={observed:.17g}; error={error:.3g}",
            flush=True,
        )


def check_input_dependent_variance(recorder):
    head = SNGPHead(2, 2, ridge_penalty=2.0).double()
    features = torch.tensor([[1.0, 0.0]], dtype=torch.float64).repeat(20, 1)
    head.update_precision(features)
    variance = head.predictive_variance(torch.eye(2, dtype=torch.float64))
    variance = variance.detach().flatten()
    recorder.check("Observed-direction variance", variance[0], 2 / 22, 1e-12)
    recorder.check("Unobserved-direction variance", variance[1], 1, 1e-12)
    recorder.details["analytic_variance"] = {
        "ridge": 2,
        "training_features": features.tolist(),
        "reference_precision": [[22, 0], [0, 2]],
        "observed_variances": variance.tolist(),
    }


def check_independent_variance_reference(recorder):
    head = SNGPHead(3, 2, ridge_penalty=3.0).double()
    observations = torch.tensor([[1.0, 0.2, -0.5], [0.7, 2.0, 0.3]], dtype=torch.float64)
    queries = torch.tensor([[0.8, -0.1, 1.1], [0.2, 0.3, -0.4]], dtype=torch.float64)
    head.update_precision(observations)
    precision = 3 * torch.eye(3, dtype=torch.float64) + observations.T @ observations
    solved = torch.linalg.solve(precision, queries.T).T
    reference = 3 * (queries * solved).sum(1, keepdim=True)
    actual = head.predictive_variance(queries)
    _, standard_deviation = head(queries)
    recorder.check(
        "Variance versus independent linear solve (max error)",
        maximum_difference(actual, reference), 0, 1e-12,
    )
    recorder.check(
        "Squared predictive SD versus reference (max error)",
        maximum_difference(standard_deviation.square(), reference), 0, 1e-12,
    )
    recorder.details["linear_solve_reference"] = {
        "ridge": 3,
        "training_features": observations.tolist(),
        "queries": queries.tolist(),
        "expected_variance": reference.detach().tolist(),
        "observed_variance": actual.detach().tolist(),
    }


def check_reconstruction_and_evaluation(recorder, output):
    device = torch.device("cpu")
    source = AuditDataset([[1, 0], [0, 1], [1, 2], [-1, 1], [2, -1]], "train_source")
    target = AuditDataset([[2, 2], [0.5, -1]], "train_target")
    validation = AuditDataset([[20, -30], [-30, 20]], "validation")
    test = AuditDataset([[100, -80], [-70, 90], [40, 50]], "test")
    sampler = WeightedRandomSampler(torch.ones(5), num_samples=8, replacement=True)
    source_loader = DataLoader(source, batch_size=2, sampler=sampler, drop_last=True)
    target_loader = DataLoader(target, batch_size=3, drop_last=True)
    validation_loader = DataLoader(validation, batch_size=2)
    test_loader = DataLoader(test, batch_size=2)

    model = TinySNGP().double()
    selected = {name: value.detach().clone() for name, value in model.state_dict().items()}
    checkpoint = output / "synthetic_selected_state.pt"
    torch.save(selected, checkpoint)
    with torch.no_grad():
        model.embedding.weight.add_(0.3)
    recorder.details["perturbed_embedding_max_change"] = maximum_difference(
        model.embedding.weight, selected["embedding.weight"]
    )
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    recorder.check(
        "Restored selected embedding (max error)",
        maximum_difference(model.embedding.weight, selected["embedding.weight"]), 0, 0,
    )
    model.requires_grad_(False)
    model.eval()
    parameters = {name: value.detach().clone() for name, value in model.named_parameters()}
    count = training.recompute_sngp_precision(model, [source_loader, target_loader], device)
    with torch.no_grad():
        train_features = model.rff(model.embedding(torch.cat([source.values, target.values])))
        validation_features = model.rff(model.embedding(validation.values))
        test_features = model.rff(model.embedding(test.values))
    reference = 2 * torch.eye(3, dtype=torch.float64) + train_features.T @ train_features
    recorder.check(
        "Frozen-weight precision reconstruction (max error)",
        maximum_difference(model.gp_head.precision_matrix, reference), 0, 1e-12,
    )
    recorder.check("Parameter change during precision reconstruction", parameter_difference(model, parameters), 0, 0)
    recorder.check("Training inputs included in reconstruction", count, 7, 0)
    visited_once = source.visits == list(range(5)) and target.visits == list(range(2))
    recorder.check("Training samples each visited exactly once", int(visited_once), 1, 0)
    recorder.check("Validation samples visited during reconstruction", len(validation.visits), 0, 0)
    recorder.check("Test samples visited during reconstruction", len(test.visits), 0, 0)
    overlap = set(source.ids + target.ids) & set(validation.ids + test.ids)
    recorder.check("Training/held-out identifier overlap", len(overlap), 0, 0)

    precision_before = model.gp_head.precision_matrix.detach().clone()
    with torch.no_grad():
        validation_loss = training._run_validation_epoch(
            model, validation_loader, None, nn.CrossEntropyLoss(), device,
            validation_loss_options(), validation_metric="classification",
        )
    assert np.isfinite(validation_loss)
    recorder.check(
        "Precision change after actual validation API",
        maximum_difference(model.gp_head.precision_matrix, precision_before), 0, 0,
    )
    predictions = evaluation.get_predictions_and_labels(model, test_loader, device)
    recorder.check("Test predictions returned", len(predictions[0]), len(test), 0)
    recorder.check(
        "Precision change after actual test API",
        maximum_difference(model.gp_head.precision_matrix, precision_before), 0, 0,
    )
    recorder.check("Parameter change after validation and test APIs", parameter_difference(model, parameters), 0, 0)
    validation_change = maximum_difference(reference + validation_features.T @ validation_features, reference)
    test_change = maximum_difference(reference + test_features.T @ test_features, reference)
    assert validation_change > 1e-6 and test_change > 1e-6
    assert all(not parameter.requires_grad for parameter in model.parameters())
    assert all(not mode and not gradients for mode, gradients, _ in model.feature_calls)
    recorder.details["frozen_reconstruction"] = {
        "training_n": count,
        "original_source_sampler_draws": 8,
        "reconstruction_source_visits": source.visits,
        "reconstruction_target_visits": target.visits,
        "all_parameters_frozen": True,
        "val_contamination_detectable_max_change": validation_change,
        "test_contamination_detectable_max_change": test_change,
        "validation_loss": float(validation_loss),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    }
    manifest = [
        {"sample_id": sample_id, "role": dataset.role,
         "input": dataset.values[index].tolist(), "label": int(dataset.labels[index])}
        for dataset in (source, target, validation, test)
        for index, sample_id in enumerate(dataset.ids)
    ]
    (output / "synthetic_input_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def check_spectral_normalization(recorder, output):
    layer = nn.Linear(3, 3, bias=False, dtype=torch.float64)
    with torch.no_grad():
        layer.weight.copy_(torch.diag(torch.tensor([7.0, 2.0, 0.5], dtype=torch.float64)))
    normalized = SpectralNorm(layer, power_iterations=1).train()
    with torch.no_grad():
        normalized.u.copy_(torch.nn.functional.normalize(torch.ones(3, dtype=torch.float64), dim=0))
    original_weight = layer.weight.detach().clone()
    trace = []
    with torch.no_grad():
        for iteration in range(1, 21):
            effective = normalized(torch.eye(3, dtype=torch.float64)).T
            trace.append({"forward_call": iteration, "power_iterations_per_call": 1,
                          "effective_spectral_norm": float(torch.linalg.svdvals(effective).max())})
    reference = torch.diag(torch.tensor([1.0, 2 / 7, 0.5 / 7], dtype=torch.float64))
    recorder.check("Effective spectral norm after 20 one-step calls", trace[-1]["effective_spectral_norm"], 1, 1e-12)
    recorder.check("Effective weight versus analytic SN reference (max error)", maximum_difference(effective, reference), 0, 1e-12)
    recorder.check("Underlying weight change during SN", maximum_difference(layer.weight, original_weight), 0, 0)
    normalized.eval()
    initial_vector = normalized.u.detach().clone()
    with torch.no_grad():
        first = normalized(torch.eye(3, dtype=torch.float64))
        second = normalized(torch.eye(3, dtype=torch.float64))
    recorder.check("SN power-vector change during evaluation", maximum_difference(normalized.u, initial_vector), 0, 0)
    recorder.check("Repeated SN evaluation output difference", maximum_difference(first, second), 0, 0)
    with (output / "spectral_norm_convergence.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(trace[0]))
        writer.writeheader()
        writer.writerows(trace)


def run_numerical_checks(output: Path):
    recorder = Recorder()
    check_input_dependent_variance(recorder)
    check_independent_variance_reference(recorder)
    check_reconstruction_and_evaluation(recorder, output)
    check_spectral_normalization(recorder, output)
    return recorder
