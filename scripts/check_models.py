"""Validate any registered ONNX checkpoint through one entry point."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from silero_onnx.models import ModelRegistry
from silero_onnx.ort import create_session
from silero_onnx.versions import DEFAULT_VERSION
from scripts.bundle import bundle_directory, validate_bundle


def check_graphs(checkpoint, directory):
    """Open every registered graph and check its exact I/O names and order."""
    spec = ModelRegistry.get(checkpoint).spec
    if set(spec.graph_io) != set(spec.model_files):
        raise ValueError(f"Incomplete graph I/O contract for {checkpoint}")
    sessions = {}
    for key, name in spec.model_files.items():
        session = create_session(str(directory / name),
                                 basic_optimization=key in spec.model_set.basic_optimization_models)
        expected_in, expected_out = spec.graph_io[key]
        actual_in = tuple(item.name for item in session.get_inputs())
        actual_out = tuple(item.name for item in session.get_outputs())
        if (actual_in, actual_out) != (expected_in, expected_out):
            raise ValueError(f"{name}: I/O mismatch: {actual_in} -> {actual_out}; "
                             f"expected {expected_in} -> {expected_out}")
        sessions[name] = session
        print(f"OK {name}", flush=True)
    return sessions


def _run(*args, env=None):
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, env=env, check=True)


def check(checkpoint, directory, *, export_validation=False, fixtures_dir=None):
    directory = Path(directory).resolve()
    spec = ModelRegistry.get(checkpoint).spec
    validate_bundle(checkpoint, directory, require_manifest=export_validation)
    sessions = check_graphs(checkpoint, directory)
    if spec.frontend_id == "ru":
        from scripts.strategies.v5.check import check as check_russian
        check_russian(checkpoint, directory, sessions)
        del sessions
        if export_validation:
            if checkpoint == "v5_ru":
                _run("scripts/strategies/v5/check_parity.py", "--models", directory)
            marker = {"v5_ru": "requires_models", "v5_6_ru": "requires_v56"}[checkpoint]
            test_env = {**os.environ, "SILERO_ONNX_MODELS": str(directory)}
            _run("-m", "pytest", "tests/", "-v", "--require-models",
                 "-m", f"{marker} or (not requires_models and not requires_v56)", env=test_env)
    elif spec.frontend_id == "fixed":
        del sessions
        from scripts.strategies.multilingual.check import check as check_fixed, smoke
        fixtures = Path(fixtures_dir).resolve() if fixtures_dir else directory
        for lower_memory in (False, True):
            if export_validation or fixtures_dir or (fixtures / "export-parity.json").is_file():
                check_fixed(directory, fixtures, lower_memory)
            else:
                smoke(checkpoint, directory, lower_memory)
    else:
        raise ValueError(f"No validation strategy for frontend {spec.frontend_id}")
    print(f"check_models: {checkpoint} passed", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--version", choices=ModelRegistry.list())
    selection.add_argument("--all-checkpoints", action="store_true")
    parser.add_argument("--models", type=Path, default=ROOT / "models/onnx")
    parser.add_argument("--fixtures-dir", type=Path, help="override multilingual reference fixtures")
    parser.add_argument("--export-validation", action="store_true",
                        help="require export manifest and full build-time parity/test gates")
    args = parser.parse_args(argv)
    checkpoints = ModelRegistry.list() if args.all_checkpoints else [args.version or DEFAULT_VERSION]
    if args.fixtures_dir and (args.all_checkpoints or
            ModelRegistry.get(checkpoints[0]).spec.frontend_id != "fixed"):
        parser.error("--fixtures-dir requires a single fixed-voice checkpoint")
    try:
        for checkpoint in checkpoints:
            check(checkpoint, bundle_directory(args.models, checkpoint),
                  export_validation=args.export_validation, fixtures_dir=args.fixtures_dir)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"check_models: {error}\n")


if __name__ == "__main__":
    main()
