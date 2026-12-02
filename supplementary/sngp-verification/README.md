# SNGP verification

This self-contained package verifies the numerical behavior of the SNGP
implementation using small synthetic inputs, regression tests, and reference
calculations. It requires no XRD images or trained XRD checkpoint. The reference
evidence contains 18 regression tests and 21 additional numerical checks.

The checks cover input-dependent predictive variance, agreement with explicit
Gram-matrix and linear-solve reference calculations, precision reconstruction
under frozen selected weights, held-out-input exclusion in a controlled caller,
and dense-layer spectral normalization. Some regression tests optimize tiny
synthetic fixtures; no XRD model is trained or retrained.

## Run the checks

Use a fresh Python 3.12 environment. The commands below are for a Linux shell;
the dependency pins target Python 3.10–3.12, with the reference run using 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python run_checks.py --output results/latest
```

The PyTorch command follows the
[official installation instructions](https://pytorch.org/get-started/previous-versions/#v260).
PyTorch is installed separately from `requirements.txt` to select the appropriate
build explicitly. `requirements-verified.txt` records the verified direct
dependency versions. The reference environment is recorded in
[`results/reference/verification_summary.json`](results/reference/verification_summary.json).

The runner exits with a nonzero status if a regression test or numerical check
fails. It writes machine-readable results, test logs, reference measurements,
environment information, and source hashes beneath the requested output folder.
`results/latest/` is ignored by Git; the committed evidence in
[`results/reference/`](results/reference/) is retained separately.

## What the evidence establishes

- **Input-dependent variance.** Controlled feature directions produce distinct
  variances, including an analytic diagonal-precision example. A separate fixture
  compares the production calculation with an independently constructed Gram
  matrix and dense linear solve.
- **Reconstruction with frozen weights.** A small synthetic checkpoint is saved,
  perturbed, restored, and frozen before the production reconstruction routine
  visits the permitted training inputs. The result is compared with
  `ridge * I + Phi.T @ Phi`; parameter and input-visit checks accompany the
  matrix comparison.
- **Validation and test exclusion.** Distinct synthetic training, validation, and
  test inputs make contamination detectable. The controlled reconstruction uses
  only the supplied training loaders, and evaluation is checked for changes to
  precision and model parameters. The loader roles remain the caller's
  responsibility: the reconstruction routine does not infer which arbitrary
  input belongs to training, validation, or test.
- **Spectral normalization.** A dense matrix with known singular values is
  checked after 20 successive forward calls, using one power iteration per
  call. Additional checks cover parameter preservation and repeatable evaluation.
  This demonstrates the tested layer's convergence and numerical behavior; it
  does not certify a unit spectral norm after one iteration or a Lipschitz bound
  for the complete encoder.

These synthetic checks do not reproduce the manuscript's XRD accuracy,
calibration, OOD-detection, or continual-learning results. They do not establish
that every historical result used this exact code snapshot, checkpoint, split,
or optimizer schedule. A result-specific provenance record is still needed for
those claims.

## Package contents

| Path | Contents |
| --- | --- |
| `source/` | Six unchanged production Python modules used by the checks. |
| `tests/` | Three copied regression-test modules. |
| `verification/` | Small synthetic fixtures, reference calculations, and reporting code. |
| `run_checks.py` | Verification entry point. |
| `results/reference/` | Committed measured results, test logs, environment and source records, and synthetic checkpoint evidence. |
| `results/portability_check.json` | Verification that an extracted archive runs independently of the original project. |
| `docs/` | LaTeX verification section and numerical-results table. |
| `requirements.txt` | Pinned verification dependencies; install PyTorch separately as above. |
| `requirements-verified.txt` | Verified direct dependency versions. |
| `UPSTREAM_SOURCE.json` | Original snapshot hashes and source provenance. |
| `SHA256SUMS.txt` | Checksums of the files supplied in this package. |

Source-file hashes identify the exact snapshot examined. The synthetic
checkpoint belongs to the verification fixture and is not a trained XRD model.
The LaTeX files describe the committed reference evidence; a fresh run writes its
own evidence to the selected output folder.

## Continuous integration

The [verification workflow](.github/workflows/verification-checks.yml) defines
checks for pushes, pull requests, and manual dispatch. It installs Python 3.12
and PyTorch 2.6.0, runs the same entry point, and checks that JSON, CSV, and JUnit
XML reports were produced. To enable this bundled workflow in the containing
repository, place it in the repository-root `.github/workflows/` directory and
adjust its working directory and dependency paths to
`supplementary/sngp-verification/`.
The workflow has read-only repository permissions and does not commit or publish
generated files.

## Source licensing

No upstream license file was found. This package does not assign a new license
to the copied implementation; source provenance is recorded in
[`UPSTREAM_SOURCE.json`](UPSTREAM_SOURCE.json).
