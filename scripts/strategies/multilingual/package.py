"""Compatibility entry point; packaging is shared by every checkpoint."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.package_models import package
from scripts.bundle import record_bundle
from silero_onnx.models import ModelRegistry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads((args.model_dir / "frontend.json").read_text(encoding="utf-8"))
    checkpoint = data["id"]
    spec = ModelRegistry.get(checkpoint).spec
    if spec.frontend_id != "fixed":
        parser.error("this compatibility command only supports fixed-voice exports")
    try:
        # Legacy fixed exports already include reviewed source and graph hashes.
        # Upgrade their metadata without re-exporting or replacing any graph.
        if not (args.model_dir / spec.manifest_name).exists():
            record_bundle(checkpoint, args.model_dir)
        package(checkpoint, args.model_dir, args.output)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"package_models: {error}\n")


if __name__ == "__main__":
    main()
