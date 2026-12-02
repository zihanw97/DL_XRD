# CPU verification results

Status: **PASS**.

Existing tests: 18; failures: 0; errors: 0.
Recorded numerical/bookkeeping checks: 21/21 passed.

| Check | Observed | Reference | Absolute error | Tolerance | Status |
|---|---:|---:|---:|---:|---|
| Observed-direction variance | 0.090909091 | 0.090909091 | 1.39e-17 | 1e-12 | PASS |
| Unobserved-direction variance | 1 | 1 | 2.22e-16 | 1e-12 | PASS |
| Variance versus independent linear solve (max error) | 2.7755576e-17 | 0 | 2.78e-17 | 1e-12 | PASS |
| Frozen-weight precision reconstruction (max error) | 8.8817842e-16 | 0 | 8.88e-16 | 1e-12 | PASS |
| Parameter change during precision reconstruction | 0 | 0 | 0 | 0 | PASS |
| Precision change after actual validation API | 0 | 0 | 0 | 0 | PASS |
| Precision change after actual test API | 0 | 0 | 0 | 0 | PASS |
| Effective spectral norm after 20 one-step calls | 1 | 1 | 0 | 1e-12 | PASS |

## Scope

- Synthetic CPU implementation checks; not verification of every historical XRD checkpoint or reported table.
- Reconstruction trusts supplied loaders; real-run split provenance still needs input-membership records.
- The saved checkpoint is a controlled synthetic state, not a validation-selected historical XRD model.
- The SN reference tests 20 successive one-step calls, not an exact bound after one call or a full-encoder Lipschitz bound.
