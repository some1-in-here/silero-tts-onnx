"""Download only reviewed checkpoints and verify them before loading."""
import hashlib
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen


def verify_checkpoint(path, expected_sha256):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected_sha256:
        raise ValueError(
            f"Checkpoint hash differs from the reviewed inventory: {path}. "
            "Review or remove the file before retrying."
        )


def resolve_checkpoint(checkpoint_id, entry, cache_dir, local_path=None):
    """Reuse a verified local/cache file or atomically cache a verified download."""
    if local_path is not None:
        path = Path(local_path)
        verify_checkpoint(path, entry["sha256"])
        return path

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{checkpoint_id}.pt"
    if path.exists():
        verify_checkpoint(path, entry["sha256"])
        return path

    print(f"Downloading {checkpoint_id} to {path}", flush=True)
    # A failed download or hash mismatch must never leave a usable cache file.
    with tempfile.NamedTemporaryFile(dir=cache_dir, suffix=".part", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with urlopen(entry["url"], timeout=60) as response, temporary.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        verify_checkpoint(temporary, entry["sha256"])
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path
