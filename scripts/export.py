"""Select Silero checkpoints and dispatch their existing export pipelines."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

SCRIPTS = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = SCRIPTS.parent / "models" / "onnx"
RUSSIAN = ("v5_ru", "v5_6_ru")
MULTILINGUAL = tuple(json.loads(
    (SCRIPTS / "strategies/multilingual/multilingual-checkpoints.json").read_text(encoding="utf-8")
))
CHECKPOINTS = RUSSIAN + MULTILINGUAL
SHARED = ("silero_stress.onnx", "ngram_core.onnx")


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
    root = Path(root)
    if "v5_ru" in selected:
        v5_dir = root if flat_russian else root / "v5_ru"
        run("strategies/v5/make_fixtures.py", v5_dir)
        run("strategies/v5/export.py", v5_dir)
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
    for checkpoint in MULTILINGUAL:
        if checkpoint in selected:
            run("strategies/multilingual/export.py", root / checkpoint, checkpoint)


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
    print(f"Exported {len(set(selected))} checkpoint(s) to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
