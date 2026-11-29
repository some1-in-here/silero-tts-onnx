"""One model directory policy for the CLI and Python API."""
import os
from pathlib import Path
import sys

from . import env
from .models.fixed import CHECKPOINTS, Version_Fixed
from .versions import MODEL_SETS, DEFAULT_VERSION


def user_models_dir():
    if sys.platform == "win32":
        root = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        root = Path.home() / "Library" / "Application Support"
    else:
        root = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return root / "silero-onnx" / "models"


def _bundle_at(root, version, files):
    root = Path(root).expanduser()
    # Prefer the per-checkpoint layout, retaining old flat bundles.
    for candidate in (root / version, root):
        if version in CHECKPOINTS:
            if (candidate / "frontend.json").is_file():
                return candidate
        elif files.get("acoustic") and (candidate / files["acoustic"]).is_file():
            return candidate
    return None


def resolve_model_dir(version=DEFAULT_VERSION, model_dir=None, *, model_files=None):
    """Explicit path > environment > user storage > checkout/working directory.

    Explicit paths and environment overrides are authoritative, even if wrong:
    the caller will report missing artifacts instead of silently falling back.
    """
    files = model_files if model_files is not None else (
        Version_Fixed(version).model_files() if version in CHECKPOINTS
        else MODEL_SETS.get(version, {}))
    configured = model_dir if model_dir is not None else env.models_dir()
    if configured:
        root = Path(configured).expanduser()
        return str(_bundle_at(root, version, files) or root)
    roots = (user_models_dir(), Path.cwd() / "models" / "onnx",
             Path(__file__).resolve().parents[1] / "models" / "onnx")
    for root in roots:
        match = _bundle_at(root, version, files)
        if match is not None:
            return str(match)
    return None
