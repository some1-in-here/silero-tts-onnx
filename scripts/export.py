"""Select Silero checkpoints and dispatch their existing export pipelines."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

SCRIPTS = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = SCRIPTS.parent / "models" / "onnx"
if str(SCRIPTS.parent) not in sys.path:
    sys.path.insert(0, str(SCRIPTS.parent))

from silero_onnx.models import ModelRegistry
from scripts.bundle import record_bundle

CHECKPOINTS = tuple(ModelRegistry.list())
RUSSIAN = tuple(key for key in CHECKPOINTS if ModelRegistry.get(key).spec.frontend_id == "ru")
MULTILINGUAL = tuple(key for key in CHECKPOINTS if ModelRegistry.get(key).spec.frontend_id == "fixed")
SHARED = tuple(ModelRegistry.get("v5_ru").spec.model_files[key]
               for key in ("stress", "ngram"))


def run(script, destination, *args):
    print(f"=== {script} -> {destination} ===", flush=True)
    subprocess.run(
        [sys.executable, str(SCRIPTS / script), *args,
         "--out-dir", str(destination)],
        check=True,
    )


def export(checkpoints, root, *, flat_russian=False):
    """Build selected bundles; reuse validated shared Russian graphs once."""
    selected = set(checkpoints)
    # A registered model without a build route is an error, never a skipped export.
    unsupported = selected - {"v5_ru", "v5_6_ru"} - set(MULTILINGUAL)
    if unsupported:
        raise ValueError("No export strategy for: " + ", ".join(sorted(unsupported)))
    if not selected:
        raise ValueError("No checkpoints selected")
    if flat_russian and not {"v5_ru", "v5_6_ru"} <= selected:
        raise ValueError("--flat-russian requires both Russian checkpoints")
    root = Path(root)
    # Fixed exporters reject nonempty destinations. Preflight before touching
    # any existing bundle, including its validated manifest.
    for checkpoint in selected.intersection(MULTILINGUAL):
        directory = root / checkpoint
        if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
            raise ValueError(f"Fixed checkpoint destination must be empty: {directory}")

    # Russian exporters may overwrite existing graphs; invalidate their old
    # manifests before starting an export that could partially replace them.
    for checkpoint in selected.intersection(RUSSIAN):
        directory = root if flat_russian else root / checkpoint
        (directory / ModelRegistry.get(checkpoint).spec.manifest_name).unlink(missing_ok=True)
    if "v5_ru" in selected:
        v5_dir = root if flat_russian else root / "v5_ru"
        run("strategies/v5/make_fixtures.py", v5_dir)
        run("strategies/v5/export.py", v5_dir)
        record_bundle("v5_ru", v5_dir)
    if "v5_6_ru" in selected:
        v56_dir = root if flat_russian else root / "v5_6_ru"
        if "v5_ru" in selected:
            if not flat_russian:
                v56_dir.mkdir(parents=True, exist_ok=True)
                for name in SHARED:
                    shutil.copy2(v5_dir / name, v56_dir / name)
        else:
            run("strategies/v5/make_fixtures.py", v56_dir, "--stress-only")
            run("strategies/v5/export_stress.py", v56_dir)
            run("strategies/v5/export_ngram.py", v56_dir)
        run("strategies/v5_6/export.py", v56_dir)
        record_bundle("v5_6_ru", v56_dir)
    for checkpoint in MULTILINGUAL:
        if checkpoint in selected:
            run("strategies/multilingual/export.py", root / checkpoint, checkpoint)
            record_bundle(checkpoint, root / checkpoint)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-checkpoints", action="store_true",
                        help="export all supported checkpoints")
    for checkpoint in CHECKPOINTS:
        parser.add_argument(f"--{checkpoint}", dest="checkpoints",
                            action="append_const", const=checkpoint,
                            help=f"export {checkpoint}")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                        help="bundle root (default: models/onnx)")
    parser.add_argument("--flat-russian", action="store_true",
                        help="put both Russian checkpoints in the bundle root for legacy CI/packaging")
    args = parser.parse_args(argv)
    if not args.all_checkpoints and not args.checkpoints:
        parser.error("select at least one checkpoint or --all-checkpoints")
    if args.all_checkpoints and args.checkpoints:
        parser.error("--all-checkpoints cannot be combined with individual selectors")
    selected = CHECKPOINTS if args.all_checkpoints else args.checkpoints
    if args.flat_russian and not set(RUSSIAN).issubset(selected):
        parser.error("--flat-russian requires both Russian checkpoints")
    try:
        export(selected, args.out_dir, flat_russian=args.flat_russian)
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode) from exc
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"export: {exc}\n")
    print(f"Exported {len(set(selected))} checkpoint(s) to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
