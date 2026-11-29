"""All built-in model metadata is available before inference."""
import json
from pathlib import Path
import subprocess
import sys

from silero_onnx.models import MODEL_SPECS, ModelRegistry
from silero_onnx.model_download import required_files
from scripts import export


def test_registry_is_complete_on_clean_import():
    result = subprocess.run(
        [sys.executable, "-c",
         "import json, sys; from silero_onnx.models import ModelRegistry; "
         "from silero_onnx.strategies import StrategyFactory; "
         "from silero_onnx.languages import LanguageRegistry; "
         "from silero_onnx.frontend import FrontendRegistry; "
         "assert StrategyFactory.list() == ModelRegistry.list(); "
         "assert LanguageRegistry.list() == FrontendRegistry.list() == ['fixed', 'ru']; "
         "assert 'torch' not in sys.modules; print(json.dumps(ModelRegistry.list()))"],
        capture_output=True, text=True, check=True,
    )
    assert set(json.loads(result.stdout)) == set(MODEL_SPECS)
    assert len(MODEL_SPECS) == 12


def test_consumers_share_registry():
    assert set(export.CHECKPOINTS) == set(ModelRegistry.list())
    for key in ModelRegistry.list():
        spec = ModelRegistry.get(key).spec
        assert spec is MODEL_SPECS[key]
        assert required_files(key) == set(spec.bundle_files)
        assert spec.archive_name == f"silero-{key}-onnx-48000.zip"
    inventory = Path(__file__).resolve().parents[1] / "scripts/strategies/multilingual/multilingual-checkpoints.json"
    assert set(json.loads(inventory.read_text(encoding="utf-8"))) == set(export.MULTILINGUAL)
