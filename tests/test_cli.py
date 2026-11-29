"""CLI boundary and backward compatibility checks."""
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest


def test_runtime_import_does_not_load_cli():
    subprocess.run(
        [sys.executable, "-c",
         "import sys; from silero_onnx import SileroTTS, EngineFactory; "
         "assert 'silero_onnx.cli' not in sys.modules"],
        check=True,
    )


def test_legacy_cli_imports():
    import silero_onnx
    from silero_onnx import cli, engine
    assert silero_onnx.main is cli.main
    assert engine.main is cli.main
    assert engine.examples_text is cli.examples_text
    assert engine.ColorHelpFormatter is cli.ColorHelpFormatter


def test_console_script_targets_cli():
    root = Path(__file__).resolve().parents[1]
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    assert config["project"]["scripts"]["silero-onnx"] == "silero_onnx.cli:main"


@pytest.mark.parametrize("flag,expected", [
    ("--help", "--model-version"),
    ("--examples", "Basic"),
    ("--model-list", "v3_en"),
    ("--speaker-list", "xenia"),
])
def test_cli_module_invocation(flag, expected):
    result = subprocess.run(
        [sys.executable, "-m", "silero_onnx.cli", flag],
        capture_output=True, encoding="utf-8", check=True,
    )
    assert expected in result.stdout
    assert not result.stderr
