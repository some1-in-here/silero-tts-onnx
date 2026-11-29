"""Model-free tests for the reviewed checkpoint cache."""
import hashlib
import io

import pytest

from scripts.strategies.multilingual import checkpoints as _checkpoints


DATA = b"reviewed checkpoint"
ENTRY = {"url": "https://example.invalid/checkpoint.pt",
         "sha256": hashlib.sha256(DATA).hexdigest()}


def test_download_and_cache(tmp_path, monkeypatch):
    calls = []

    def download(url, timeout):
        calls.append(url)
        return io.BytesIO(DATA)

    monkeypatch.setattr(_checkpoints, "urlopen", download)
    path = _checkpoints.resolve_checkpoint("v3_en", ENTRY, tmp_path)
    assert path == tmp_path / "v3_en.pt"
    assert path.read_bytes() == DATA
    assert _checkpoints.resolve_checkpoint("v3_en", ENTRY, tmp_path) == path
    assert calls == [ENTRY["url"]]
    assert list(tmp_path.iterdir()) == [path]


def test_wrong_download_is_not_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(_checkpoints, "urlopen",
                        lambda *args, **kwargs: io.BytesIO(b"wrong"))
    with pytest.raises(ValueError, match="hash differs"):
        _checkpoints.resolve_checkpoint("v3_en", ENTRY, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_local_override_is_verified(tmp_path):
    path = tmp_path / "local.pt"
    path.write_bytes(DATA)
    assert _checkpoints.resolve_checkpoint("v3_en", ENTRY, tmp_path, path) == path
    path.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="hash differs"):
        _checkpoints.resolve_checkpoint("v3_en", ENTRY, tmp_path, path)
