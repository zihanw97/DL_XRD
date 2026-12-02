"""Portable CLI orchestration; generated results are separate from source."""

import argparse
import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback
import xml.etree.ElementTree as ET

from . import __version__
from .reporting import write_reports


PROJECT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT / "source"
PRODUCTION_FILES = [
    "source/models.py", "source/training.py", "source/evaluation.py",
    "source/losses.py", "source/model_continual_learning.py", "source/datasets.py",
    "tests/test_sngp.py", "tests/test_spectral_norm.py", "tests/test_continual_sngp.py",
]
LIMITATIONS = [
    "Synthetic CPU implementation checks; not verification of every historical XRD checkpoint or reported table.",
    "Reconstruction trusts supplied loaders; real-run split provenance still needs input-membership records.",
    "The saved checkpoint is a controlled synthetic state, not a validation-selected historical XRD model.",
    "The SN reference tests 20 successive one-step calls, not an exact bound after one call or a full-encoder Lipschitz bound.",
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def configure_cpu():
    for key, value in {
        "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1", "MPLBACKEND": "Agg",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTHONDONTWRITEBYTECODE": "1",
    }.items():
        os.environ[key] = value
    os.environ["PYTHONPATH"] = str(SOURCE)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(SOURCE))


def run_unit_tests(output):
    xml_path = output / "unit_test_results.xml"
    xml_path.unlink(missing_ok=True)
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
               "tests", "--junitxml=" + str(xml_path)]
    process = subprocess.run(
        command, cwd=PROJECT, env=os.environ.copy(), stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, timeout=120, check=False,
    )
    portable_output = process.stdout.replace(str(PROJECT), "{PROJECT_ROOT}")
    portable_output = portable_output.replace(str(output), "{OUTPUT_DIR}")
    portable_command = "python -m pytest -q -p no:cacheprovider tests --junitxml={OUTPUT_DIR}/unit_test_results.xml"
    (output / "unit_tests.log").write_text(
        "COMMAND: " + portable_command + "\nCPU only; one thread; headless Matplotlib.\n\n"
        + portable_output
    )
    counts = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
    if xml_path.exists():
        tree = ET.parse(xml_path)
        for suite in tree.getroot().iter("testsuite"):
            for key in counts:
                counts[key] += int(suite.attrib.get(key, 0))
            # The hostname is unrelated to the numerical verification.
            suite.attrib.pop("hostname", None)
        tree.write(xml_path, encoding="utf-8", xml_declaration=True)
    return process.returncode, counts, portable_command


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run small CPU-only SNGP verification checks.")
    parser.add_argument("--output", type=Path, default=PROJECT / "results" / "latest",
                        help="Generated reports (default: results/latest). Existing generated files are replaced.")
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()
    if output == PROJECT or output == SOURCE or SOURCE in output.parents:
        parser.error("Choose an output directory separate from the source directory.")
    output.mkdir(parents=True, exist_ok=True)
    (output / "verification_summary.json").unlink(missing_ok=True)
    (output / "runner_error.log").unlink(missing_ok=True)
    configure_cpu()
    started = time.perf_counter()
    production_before = {name: sha(PROJECT / name) for name in PRODUCTION_FILES}
    print("Running existing regression tests on CPU...", flush=True)
    try:
        returncode, counts, command = run_unit_tests(output)
        print("Existing tests: " + json.dumps(counts), flush=True)
        import numpy as np
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.manual_seed(17)
        np.random.seed(17)
        from .checks import run_numerical_checks
        recorder = run_numerical_checks(output)
        unchanged = production_before == {name: sha(PROJECT / name) for name in PRODUCTION_FILES}
        assert unchanged and not torch.cuda.is_initialized()
        for name in ("models", "training", "evaluation"):
            module_file = Path(sys.modules[name].__file__).resolve()
            assert module_file.parent == SOURCE.resolve(), f"Unexpected import location: {name}"
        numerical_passed = all(row["status"] == "PASS" for row in recorder.rows)
        passed = (
            returncode == 0
            and counts == {"tests": 18, "failures": 0, "errors": 0, "skipped": 0}
            and len(recorder.rows) == 21
            and numerical_passed
        )
        package_files = sorted(
            [PROJECT / "run_checks.py", PROJECT / "pyproject.toml"]
            + list((PROJECT / "verification").glob("*.py"))
            + [PROJECT / "tests" / "conftest.py"]
        )
        summary = {
            "status": "PASS" if passed else "FAIL",
            "package_version": __version__,
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "elapsed_seconds": time.perf_counter() - started,
            "device": "cpu", "cpu_threads": torch.get_num_threads(),
            "cuda_initialized": torch.cuda.is_initialized(),
            "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
            "dependency_versions": {
                name: importlib.metadata.version(name)
                for name in ("torch", "numpy", "scipy", "scikit-learn", "matplotlib", "Pillow", "pytest")
            },
            "torch_compiled_cuda_version": torch.version.cuda,
            "platform": platform.platform(), "seed": 17,
            "existing_unit_tests": counts, "unit_test_returncode": returncode,
            "measured_checks": len(recorder.rows),
            "measured_checks_passed": sum(row["status"] == "PASS" for row in recorder.rows),
            "production_source_sha256": production_before,
            "verification_code_sha256": {str(file.relative_to(PROJECT)): sha(file) for file in package_files},
            "production_sources_unchanged": unchanged,
            "details": recorder.details, "limitations": LIMITATIONS,
            "unit_test_command": command,
            "unit_test_hostname_removed_for_portability": True,
        }
        write_reports(output, recorder.rows, summary)
        (output / "verification_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps({"status": summary["status"], "unit_tests": counts,
                          "recorded_checks": len(recorder.rows), "output": str(output)}), flush=True)
        return 0 if passed else 1
    except Exception:
        error = traceback.format_exc().replace(str(PROJECT), "{PROJECT_ROOT}")
        (output / "runner_error.log").write_text(error)
        raise
