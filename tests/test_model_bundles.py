"""Offline contract tests for unified export manifests and packaging."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from scripts import bundle, package_models, check_models
from silero_onnx.models import ModelRegistry


@pytest.fixture
def exported(tmp_path, monkeypatch):
    monkeypatch.setattr(bundle, "source_identity", lambda _: {"sha256": "a" * 64, "bytes": 42})

    def create(checkpoint):
        spec = ModelRegistry.get(checkpoint).spec
        directory = tmp_path / checkpoint
        directory.mkdir()
        for name in spec.model_files.values():
            (directory / name).write_bytes(name.encode())
        if spec.frontend_id == "fixed":
            from test_multilingual import data
            frontend = data()
            source = bundle.source_metadata(checkpoint)
            frontend.update(id=checkpoint, spectral="istft" in spec.model_files,
                            source_sha256=source["sha256"], model_license=source["license"],
                            graphs={name: bundle.identity(directory / name)
                                    for name in spec.model_files.values()})
            (directory / "frontend.json").write_text(json.dumps(frontend), encoding="utf-8")
        bundle.record_bundle(checkpoint, directory)
        return directory
    return create


@pytest.mark.parametrize("checkpoint", ModelRegistry.list())
def test_package_every_registered_checkpoint(tmp_path, exported, checkpoint):
    spec = ModelRegistry.get(checkpoint).spec
    directory = exported(checkpoint)
    archive = tmp_path / spec.archive_name
    package_models.main(["--version", checkpoint, "--models", str(tmp_path), "--zip", str(archive)])
    with ZipFile(archive) as z:
        assert set(z.namelist()) == set(spec.bundle_files) | {
            spec.manifest_name, "MODEL-LICENSE.txt", "ATTRIBUTION.md", "SOURCE.json"}
        manifest = json.loads(z.read(spec.manifest_name))
        assert manifest["checkpoint"] == checkpoint
        assert manifest["source"]["license"] == bundle.source_metadata(checkpoint)["license"]
        assert z.testzip() is None
        for name in spec.bundle_files:
            assert hashlib.sha256(z.read(name)).hexdigest() == manifest["files"][name]["sha256"]
    with pytest.raises(FileExistsError):
        package_models.package(checkpoint, directory, archive)


@pytest.mark.parametrize("checkpoint", ["v5_ru", "v3_en"])
def test_tampered_bundle_is_rejected(tmp_path, exported, checkpoint):
    directory = exported(checkpoint)
    spec = ModelRegistry.get(checkpoint).spec
    (directory / spec.model_files["acoustic"]).write_bytes(b"changed")
    archive = tmp_path / spec.archive_name
    with pytest.raises(ValueError, match="hash mismatch|manifest differs|Graph hash/size mismatch"):
        package_models.package(checkpoint, directory, archive)
    assert not archive.exists()


@pytest.mark.parametrize("checkpoint", ModelRegistry.list())
def test_graph_contracts(tmp_path, exported, monkeypatch, checkpoint):
    directory = exported(checkpoint)
    spec = ModelRegistry.get(checkpoint).spec
    from types import SimpleNamespace
    reverse = {name: key for key, name in spec.model_files.items()}
    class Session:
        def __init__(self, path, **kwargs):
            self.inputs, self.outputs = spec.graph_io[reverse[Path(path).name]]
        def get_inputs(self):
            return [SimpleNamespace(name=name) for name in self.inputs]
        def get_outputs(self):
            return [SimpleNamespace(name=name) for name in self.outputs]
    monkeypatch.setattr(check_models, "create_session", Session)
    assert set(check_models.check_graphs(checkpoint, directory)) == set(spec.model_files.values())


def test_validation_rejects_graph_io_drift(exported, monkeypatch):
    directory = exported("v3_en")
    from types import SimpleNamespace
    class Session:
        def get_inputs(self):
            return [SimpleNamespace(name="wrong")]
        def get_outputs(self):
            return []
    monkeypatch.setattr(check_models, "create_session", lambda *_a, **_kw: Session())
    with pytest.raises(ValueError, match="I/O mismatch"):
        check_models.check_graphs("v3_en", directory)

def test_packaging_rejects_file_changed_after_validation(tmp_path, exported, monkeypatch):
    checkpoint = "v5_ru"
    directory = exported(checkpoint)
    spec = ModelRegistry.get(checkpoint).spec
    archive = tmp_path / spec.archive_name
    original = package_models.validate_bundle

    def change_after_validation(*args, **kwargs):
        manifest = original(*args, **kwargs)
        (directory / spec.model_files["acoustic"]).write_bytes(b"changed after validation")
        return manifest

    monkeypatch.setattr(package_models, "validate_bundle", change_after_validation)
    with pytest.raises(ValueError, match="Archive payload changed"):
        package_models.package(checkpoint, directory, archive)
    assert not archive.exists()


def test_download_roundtrip_preserves_and_checks_manifest(tmp_path, exported):
    from silero_onnx.model_download import _unpack
    checkpoint = "v3_en"
    spec = ModelRegistry.get(checkpoint).spec
    directory = exported(checkpoint)
    archive = tmp_path / spec.archive_name
    package_models.package(checkpoint, directory, archive)
    installed = tmp_path / "installed"
    installed.mkdir()
    _unpack(archive, installed, checkpoint)
    assert bundle.validate_bundle(checkpoint, installed) == bundle.validate_bundle(checkpoint, directory)
    tampered = tmp_path / "tampered.zip"
    with ZipFile(archive) as source, ZipFile(tampered, "w") as target:
        for name in source.namelist():
            target.writestr(name, b"wrong graph" if name == "acoustic.onnx" else source.read(name))
    from silero_onnx.errors import ModelDownloadError
    with pytest.raises(ModelDownloadError, match="hash/size mismatch"):
        _unpack(tampered, installed, checkpoint)
