"""Model payload fingerprinting without the export stack."""
import hashlib

import pytest

from scripts.build_info import compare_payloads, payload
from silero_onnx.model_download import required_files


@pytest.mark.parametrize("checkpoint", ["v5_ru", "v5_6_ru", "v3_en", "v5_turkic"])
def test_payload_fingerprints_and_comparison(tmp_path, checkpoint):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    names = required_files(checkpoint)
    for name in names:
        for directory in (first, second):
            (directory / name).write_bytes(b"identical payload")
    left = payload(checkpoint, first)
    assert set(left) == names
    assert all(value["sha256"] == hashlib.sha256(b"identical payload").hexdigest()
               for value in left.values())
    assert compare_payloads(left, payload(checkpoint, second)) == []

    changed = sorted(names)[0]
    (second / changed).write_bytes(b"changed payload")
    assert compare_payloads(left, payload(checkpoint, second)) == [changed]
    (second / changed).unlink()
    with pytest.raises(FileNotFoundError):
        payload(checkpoint, second)
