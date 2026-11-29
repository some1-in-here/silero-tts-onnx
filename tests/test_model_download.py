"""Offline tests for release lookup, verified downloads and CLI dispatch."""
import hashlib
import io
import json
from zipfile import ZipFile

import pytest

from silero_onnx import ModelDownloadError, model_download as models
from silero_onnx import cli, env


@pytest.fixture(autouse=True)
def default_model_repository(monkeypatch):
    monkeypatch.delenv(env.MODELS_REPOSITORY_VAR, raising=False)



def archive_bytes(checkpoint, extra=None, omit=None):
    data = io.BytesIO()
    with ZipFile(data, "w") as archive:
        for name in models.required_files(checkpoint) - {omit}:
            if name == "frontend.json":
                from test_multilingual import data as frontend_data
                frontend = frontend_data()
                frontend["id"] = checkpoint
                archive.writestr(name, json.dumps(frontend))
            else:
                archive.writestr(name, b"test model")
        if extra:
            archive.writestr(extra, b"unexpected")
    return data.getvalue()


def mock_release(monkeypatch, data, checkpoint="v5_ru", digest=None, size=None,
                 repository=None, asset_repository=None):
    repository = repository or env.models_repository()
    asset_repository = asset_repository or repository
    asset = {
        "name": f"silero-{checkpoint}-onnx-48000.zip",
        "browser_download_url": f"https://github.com/{asset_repository}/releases/download/v0.9.0/model.zip",
        "digest": digest or "sha256:" + hashlib.sha256(data).hexdigest(),
        "size": len(data) if size is None else size,
    }
    def request(url):
        return io.BytesIO(json.dumps({"assets": [asset]}).encode() if
                          url == f"https://api.github.com/repos/{repository}/releases/latest" else data)
    monkeypatch.setattr(models, "_request", request)


def test_download_verified_bundle_and_reuse(tmp_path, monkeypatch):
    data = archive_bytes("v5_ru")
    mock_release(monkeypatch, data)
    target = models.download_model("v5_ru", root=tmp_path)
    assert target == tmp_path / "v5_ru"
    assert {p.name for p in target.iterdir()} == models.required_files("v5_ru")
    monkeypatch.setattr(models, "_request", lambda *_: pytest.fail("unexpected network"))
    assert models.download_model("v5_ru", root=tmp_path) == target


@pytest.mark.parametrize("kind", ["digest", "size", "traversal", "missing", "corrupt"])
def test_failed_download_leaves_no_bundle(tmp_path, monkeypatch, kind):
    data = archive_bytes("v5_ru",
                         extra="../escape.onnx" if kind == "traversal" else None,
                         omit="acoustic_v5_ru.onnx" if kind == "missing" else None)
    if kind == "corrupt":
        data = b"not a zip"
    mock_release(monkeypatch, data,
                 digest="sha256:" + "0" * 64 if kind == "digest" else None,
                 size=len(data) + 1 if kind == "size" else None)
    with pytest.raises(ModelDownloadError):
        models.download_model("v5_ru", root=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_incomplete_directory_is_not_overwritten(tmp_path, monkeypatch):
    target = tmp_path / "v5_ru"
    target.mkdir()
    (target / "keep.txt").write_text("keep")
    monkeypatch.setattr(models, "_request", lambda *_: pytest.fail("unexpected network"))
    with pytest.raises(ModelDownloadError, match="overwrite"):
        models.download_model("v5_ru", root=tmp_path)
    assert (target / "keep.txt").read_text() == "keep"


@pytest.mark.parametrize("checkpoint", models.SUPPORTED)
def test_unpublished_asset_is_reported(monkeypatch, checkpoint):
    release = {"tag_name": "v99.0.0", "assets": []}
    monkeypatch.setattr(models, "_request", lambda *_: io.BytesIO(json.dumps(release).encode()))
    with pytest.raises(ModelDownloadError, match="No published archive.*v99.0.0"):
        models._asset(checkpoint, env.DEFAULT_MODELS_REPOSITORY)


def test_release_is_resolved_dynamically(monkeypatch):
    for tag in ("v1.2.3", "v99.0.0"):
        asset = {
            "name": "silero-v5_ru-onnx-48000.zip",
            "browser_download_url": f"https://github.com/{env.DEFAULT_MODELS_REPOSITORY}/releases/download/{tag}/silero-v5_ru-onnx-48000.zip",
            "digest": "sha256:" + "a" * 64,
            "size": 123,
        }
        release = {"tag_name": tag, "assets": [asset]}
        monkeypatch.setattr(models, "_request", lambda *_: io.BytesIO(json.dumps(release).encode()))
        assert models._asset("v5_ru", env.DEFAULT_MODELS_REPOSITORY) == asset


def test_no_stable_release(monkeypatch):
    from urllib.error import HTTPError

    def request(url):
        raise HTTPError(url, 404, "Not Found", {}, None)

    monkeypatch.setattr(models, "_request", request)
    with pytest.raises(ModelDownloadError, match="No stable release"):
        models._asset("v5_ru", env.DEFAULT_MODELS_REPOSITORY)


def test_cli_download(tmp_path, monkeypatch, capsys):
    mock_release(monkeypatch, archive_bytes("v5_ru"))
    cli.main(["models", "download", "v5_ru", "--models-dir", str(tmp_path)])
    assert str(tmp_path / "v5_ru") in capsys.readouterr().out


def test_download_opt_in(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("SILERO_ONNX_MODELS", raising=False)
    monkeypatch.setattr(cli, "resolve_model_dir", lambda *_: None)
    monkeypatch.setattr(models, "download_model", lambda *_: pytest.fail("unexpected download"))
    monkeypatch.setattr(cli, "SileroTTS", lambda **_: (_ for _ in ()).throw(
        models.ModelDownloadError("no local model")))
    with pytest.raises(SystemExit, match="no local model"):
        cli.main(["Hello"])
    called = []
    def download(checkpoint):
        called.append(checkpoint)
        return tmp_path
    monkeypatch.setattr(models, "download_model", download)
    with pytest.raises(SystemExit, match="no local model"):
        cli.main(["--download", "Hello"])
    assert called == ["v5_6_ru"]


@pytest.mark.parametrize("checkpoint", models.SUPPORTED)
def test_download_every_supported_checkpoint(tmp_path, monkeypatch, checkpoint):
    mock_release(monkeypatch, archive_bytes(checkpoint), checkpoint=checkpoint)
    target = models.download_model(checkpoint, root=tmp_path)
    assert models.is_complete_bundle(target, checkpoint)


def test_wrong_multilingual_checkpoint_is_rejected(tmp_path, monkeypatch):
    mock_release(monkeypatch, archive_bytes("v3_de"), checkpoint="v3_en")
    with pytest.raises(ModelDownloadError, match="Invalid model bundle"):
        models.download_model("v3_en", root=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_installed_list_is_offline(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(models, "_request", lambda *_: pytest.fail("unexpected network"))
    target = tmp_path / "v5_ru"
    target.mkdir()
    for name in models.required_files("v5_ru"):
        (target / name).write_bytes(b"test")
    monkeypatch.setattr(models, "resolve_model_dir",
                        lambda checkpoint: target if checkpoint == "v5_ru" else None)
    cli.main(["models", "list"])
    assert capsys.readouterr().out.strip() == f"v5_ru  {target}"


def test_download_does_not_override_explicit_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "download_model", lambda *_: pytest.fail("unexpected download"))
    with pytest.raises(SystemExit, match="Explicit model directory"):
        cli.main(["--download", "--models-dir", str(tmp_path), "Hello"])

def test_cli_download_error_is_one_line(monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise ModelDownloadError("archive unavailable")

    monkeypatch.setattr(models, "download_model", fail)
    with pytest.raises(SystemExit) as error:
        cli.main(["models", "download", "v5_ru"])
    assert error.value.code == 1
    assert capsys.readouterr().err == "silero-onnx: error: archive unavailable\n"


@pytest.mark.parametrize("repository", ["my-fork/silero-onnx", "owner/renamed.repo"])
def test_repository_override_is_read_at_download_time(tmp_path, monkeypatch, repository):
    monkeypatch.setenv(env.MODELS_REPOSITORY_VAR, repository)
    assert env.models_repository() == repository
    mock_release(monkeypatch, archive_bytes("v5_ru"), repository=repository)
    assert models.download_model("v5_ru", root=tmp_path) == tmp_path / "v5_ru"


def test_reject_asset_from_other_repository(tmp_path, monkeypatch):
    monkeypatch.setenv(env.MODELS_REPOSITORY_VAR, "my-fork/silero-onnx")
    mock_release(monkeypatch, archive_bytes("v5_ru"), asset_repository="other/project")
    with pytest.raises(ModelDownloadError, match="trusted URL"):
        models.download_model("v5_ru", root=tmp_path)


@pytest.mark.parametrize("repository", ["https://github.com/a/b", "owner/../repo", "owner/..", "owner/repo?x", "repo"])
def test_invalid_repository_rejected_without_network(tmp_path, monkeypatch, repository):
    monkeypatch.setenv(env.MODELS_REPOSITORY_VAR, repository)
    monkeypatch.setattr(models, "_request", lambda *_: pytest.fail("unexpected network"))
    with pytest.raises(ModelDownloadError, match=env.MODELS_REPOSITORY_VAR):
        models.download_model("v5_ru", root=tmp_path)
