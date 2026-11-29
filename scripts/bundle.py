"""Shared export-bundle manifest and integrity checks (no PyTorch import)."""
import json
from pathlib import Path
import tempfile

from silero_onnx.models import ModelRegistry
from silero_onnx.languages.fixed import Language_Fixed
from scripts.build_info import identity, payload, source_identity
from scripts.strategies._common import HUB_REVISION

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = ROOT / "scripts/strategies/multilingual/multilingual-checkpoints.json"


def bundle_directory(root, checkpoint):
    """Accept an explicit checkpoint directory or a root of nested bundles."""
    root = Path(root)
    nested = root / checkpoint
    return nested if nested.is_dir() else root


def source_metadata(checkpoint):
    spec = ModelRegistry.get(checkpoint).spec
    if spec.frontend_id == "fixed":
        return json.loads(INVENTORY.read_text(encoding="utf-8"))[checkpoint]
    if spec.frontend_id == "ru":
        return {
            "url": f"https://models.silero.ai/models/tts/ru/{checkpoint}.pt",
            "license": "CC-BY-NC-SA-4.0",
            "license_url": f"https://github.com/snakers4/silero-models/blob/{HUB_REVISION}/LICENSE",
            "upstream_revision": HUB_REVISION,
        }
    raise ValueError(f"No reviewed source metadata for {checkpoint}")


def verify_frontend(checkpoint, directory, source, files):
    spec = ModelRegistry.get(checkpoint).spec
    if spec.frontend_id != "fixed":
        return
    frontend = Language_Fixed(models_dir=directory)
    if frontend.bundle_id != checkpoint:
        raise ValueError(f"Frontend checkpoint mismatch: {frontend.bundle_id}")
    data = frontend.data
    if data["source_sha256"] != source["sha256"]:
        raise ValueError("Source checkpoint identity is not reviewed")
    expected = {name: files[name] for name in spec.model_files.values()}
    if data["graphs"] != expected:
        raise ValueError("Graph hash/size mismatch: frontend manifest differs from registered payload")
    if data["spectral"] != ("istft" in spec.model_files):
        raise ValueError("Frontend spectral topology mismatch")
    if data["model_license"] != source["license"]:
        raise ValueError("Frontend license differs from reviewed source")


def _files(checkpoint, directory):
    records = payload(checkpoint, directory)
    if not all(record["bytes"] > 0 for record in records.values()):
        raise ValueError("Empty file in model bundle")
    return records


def record_bundle(checkpoint, directory):
    """Fingerprint a successful export before any later packaging."""
    directory = Path(directory)
    spec = ModelRegistry.get(checkpoint).spec
    source = source_metadata(checkpoint)
    files = _files(checkpoint, directory)
    if spec.frontend_id == "ru":
        source = {**source, **source_identity(checkpoint)}
    verify_frontend(checkpoint, directory, source, files)
    manifest = {"format": 1, "checkpoint": checkpoint, "sample_rate": 48000,
                "source": source, "files": files}
    path = directory / spec.manifest_name
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        temporary = Path(temp) / path.name
        temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8")
        temporary.replace(path)
    return manifest


def validate_bundle(checkpoint, directory, *, require_manifest=True):
    """Validate exact registered files and recorded hashes, without sessions."""
    directory = Path(directory)
    spec = ModelRegistry.get(checkpoint).spec
    source = source_metadata(checkpoint)
    files = _files(checkpoint, directory)
    verify_frontend(checkpoint, directory, source, files)
    path = directory / spec.manifest_name
    if not path.is_file():
        if require_manifest:
            raise ValueError(f"Missing export manifest: {path}; run scripts/export.py")
        return None
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (manifest["format"] != 1 or manifest["checkpoint"] != checkpoint
            or manifest["sample_rate"] != 48000 or manifest["files"] != files):
        raise ValueError(f"Bundle identity/hash mismatch: {checkpoint}")
    if any(manifest["source"].get(key) != value for key, value in source.items()):
        raise ValueError("Bundle source metadata mismatch")
    if spec.frontend_id == "ru":
        digest = manifest["source"].get("sha256", "")
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Missing original checkpoint SHA-256")
    return manifest
