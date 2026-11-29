"""Regression tests for the embeddable runtime and model lookup."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from silero_onnx import ModelNotFoundError, ModelLoadError, SileroTTS
from silero_onnx import env, model_paths
from silero_onnx.models.fixed import Version_Fixed
from silero_onnx.versions import MODEL_SETS


def make_bundle(root, version):
    root.mkdir(parents=True, exist_ok=True)
    if version in MODEL_SETS:
        files = MODEL_SETS[version]
    else:
        files = Version_Fixed(version).model_files()
        (root / "frontend.json").write_text(json.dumps({"id": version}))
    for name in files.values():
        (root / name).touch()
    return root


@pytest.mark.parametrize("version", ["v5_ru", "v5_6_ru", "v3_en", "v4_indic"])
def test_lookup_nested_and_flat(version, tmp_path, monkeypatch):
    nested = make_bundle(tmp_path / "nested" / version, version)
    flat = make_bundle(tmp_path / "flat", version)
    monkeypatch.setenv(env.MODELS_DIR_VAR, str(tmp_path / "nested"))
    assert Path(model_paths.resolve_model_dir(version)) == nested
    assert Path(model_paths.resolve_model_dir(version, flat)) == flat
    assert Path(model_paths.resolve_model_dir(version, nested)) == nested


def test_user_directory_and_authoritative_override(tmp_path, monkeypatch):
    monkeypatch.delenv(env.MODELS_DIR_VAR, raising=False)
    monkeypatch.setattr(model_paths, "user_models_dir", lambda: tmp_path / "user")
    monkeypatch.chdir(tmp_path)
    user = make_bundle(tmp_path / "user" / "v5_6_ru", "v5_6_ru")
    make_bundle(tmp_path / "models" / "onnx" / "v5_6_ru", "v5_6_ru")
    assert Path(model_paths.resolve_model_dir()) == user
    wrong = tmp_path / "wrong"
    monkeypatch.setenv(env.MODELS_DIR_VAR, str(wrong))
    with pytest.raises(ModelNotFoundError):
        SileroTTS()


def test_runtime_can_be_imported_after_torch():
    # Stand-in makes this regression test independent of the export stack.
    # Actual PyTorch coexistence is checked in the full-export workflow.
    code = "import sys, types; sys.modules['torch'] = types.ModuleType('torch'); import silero_onnx"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_session_error_is_catchable(tmp_path, monkeypatch):
    bundle = make_bundle(tmp_path / "v5_ru", "v5_ru")
    def fail(*args, **kwargs):
        raise RuntimeError("broken ONNX")
    monkeypatch.setattr("silero_onnx.engine.create_session", fail)
    with pytest.raises(ModelLoadError, match="broken ONNX"):
        SileroTTS(model_dir=bundle, version="v5_ru")

def test_autodiscovery_skips_wrong_fixed_bundle(tmp_path, monkeypatch):
    monkeypatch.delenv(env.MODELS_DIR_VAR, raising=False)
    user = make_bundle(tmp_path / "user", "v3_en")
    monkeypatch.setattr(model_paths, "user_models_dir", lambda: user)
    monkeypatch.chdir(tmp_path)
    expected = make_bundle(tmp_path / "models" / "onnx" / "v3_de", "v3_de")
    assert Path(model_paths.resolve_model_dir("v3_de")) == expected
    # Explicit selection still reports the actual mismatch rather than falling back.
    assert Path(model_paths.resolve_model_dir("v3_de", user)) == user


def test_autodiscovery_skips_partial_bundle(tmp_path, monkeypatch):
    monkeypatch.delenv(env.MODELS_DIR_VAR, raising=False)
    user = make_bundle(tmp_path / "user" / "v5_ru", "v5_ru")
    (user / "vocoder_v5_ru.onnx").unlink()
    monkeypatch.setattr(model_paths, "user_models_dir", lambda: user.parent)
    monkeypatch.chdir(tmp_path)
    expected = make_bundle(tmp_path / "models" / "onnx" / "v5_ru", "v5_ru")
    assert Path(model_paths.resolve_model_dir("v5_ru")) == expected
    assert Path(model_paths.resolve_model_dir("v5_ru", user.parent)) == user
