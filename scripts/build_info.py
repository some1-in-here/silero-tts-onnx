"""Record export provenance and optionally compare two model payloads."""
import argparse
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.strategies._common import HUB_REVISION
from silero_onnx.models.fixed import CHECKPOINTS, Version_Fixed
from silero_onnx.versions import MODEL_SETS


def identity(path):
    with path.open("rb") as stream:
        return {"sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
                "bytes": path.stat().st_size}


def payload(checkpoint, directory):
    if checkpoint in MODEL_SETS:
        names = MODEL_SETS[checkpoint].values()
    else:
        names = [*Version_Fixed(checkpoint).model_files().values(), "frontend.json"]
    return {name: identity(directory / name) for name in sorted(names)}


def compare_payloads(first, second):
    return sorted(name for name in first.keys() | second.keys()
                  if first.get(name) != second.get(name))


def source_identity(checkpoint):
    if checkpoint in CHECKPOINTS:
        return identity(ROOT / "models" / "torch" / f"{checkpoint}.pt")
    import torch
    path = (Path(torch.hub.get_dir()) / f"snakers4_silero-models_{HUB_REVISION}"
            / "src" / "silero" / "model" / f"{checkpoint}.pt")
    return identity(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", choices=sorted((*MODEL_SETS, *CHECKPOINTS)),
                        required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--compare-models", type=Path)
    args = parser.parse_args()
    graphs = payload(args.checkpoint, args.models)
    info = {
        "checkpoint": args.checkpoint,
        "revision": subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "upstream_hub_revision": HUB_REVISION if args.checkpoint in MODEL_SETS else None,
        "source_checkpoint": source_identity(args.checkpoint),
        "dependencies": dict(sorted(
            (dist.metadata["Name"], dist.version) for dist in metadata.distributions()
            if dist.metadata.get("Name"))),
        "constraints": identity(ROOT / "scripts" / "constraints-export.txt"),
        "payload": graphs,
    }
    different = []
    if args.compare_models:
        other = payload(args.checkpoint, args.compare_models)
        different = compare_payloads(graphs, other)
        info["repeat_export"] = {
            "byte_identical": not different,
            "different_files": different,
            "payload": other,
        }
    destination = args.models / "build-info.json"
    destination.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(destination)
    if args.compare_models:
        if different:
            raise SystemExit("Non-identical model payloads: " + ", ".join(different))
        print("Model payloads are byte-identical across both exports")


if __name__ == "__main__":
    main()
