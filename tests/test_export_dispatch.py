"""Model-free coverage for the top-level export dispatcher."""
from pathlib import Path

import pytest

from scripts import export as dispatcher


@pytest.fixture
def calls(monkeypatch):
    recorded = []

    def fake_run(script, destination, *args):
        recorded.append((script, destination, args))
        if script == "strategies/v5/export.py":
            destination.mkdir(parents=True, exist_ok=True)
            for name in dispatcher.SHARED:
                (destination / name).write_bytes(b"validated")

    monkeypatch.setattr(dispatcher, "run", fake_run)
    monkeypatch.setattr(dispatcher, "record_bundle", lambda *_: None)
    return recorded


def test_single_v56(tmp_path, calls):
    dispatcher.main(["--v5_6_ru", "--out-dir", str(tmp_path)])
    assert calls == [
        ("strategies/v5/make_fixtures.py", tmp_path / "v5_6_ru", ("--stress-only",)),
        ("strategies/v5/export_stress.py", tmp_path / "v5_6_ru", ()),
        ("strategies/v5/export_ngram.py", tmp_path / "v5_6_ru", ()),
        ("strategies/v5_6/export.py", tmp_path / "v5_6_ru", ()),
    ]


def test_multiple_and_shared(tmp_path, calls):
    dispatcher.main(["--v5_6_ru", "--v3_en", "--v5_ru", "--out-dir", str(tmp_path)])
    assert [row[0] for row in calls] == [
        "strategies/v5/make_fixtures.py", "strategies/v5/export.py",
        "strategies/v5_6/export.py", "strategies/multilingual/export.py",
    ]
    assert calls[-1] == ("strategies/multilingual/export.py", tmp_path / "v3_en", ("v3_en",))
    for name in dispatcher.SHARED:
        assert (tmp_path / "v5_6_ru" / name).read_bytes() == b"validated"


def test_all(tmp_path, calls):
    dispatcher.main(["--all-checkpoints", "--out-dir", str(tmp_path)])
    assert len(dispatcher.CHECKPOINTS) == 12
    assert {row[2][0] for row in calls if row[0] == "strategies/multilingual/export.py"} == set(dispatcher.MULTILINGUAL)
    assert len(calls) == 13


def test_flat_russian(tmp_path, calls):
    dispatcher.main(["--v5_ru", "--v5_6_ru", "--flat-russian", "--out-dir", str(tmp_path)])
    assert len(calls) == 3
    assert all(row[1] == tmp_path for row in calls)


@pytest.mark.parametrize("args", [[], ["--unknown"], ["--all-checkpoints", "--v3_en"], ["--v3_en", "--flat-russian"]])
def test_bad_arguments(args):
    with pytest.raises(SystemExit) as exc:
        dispatcher.main(args)
    assert exc.value.code == 2

def test_existing_fixed_bundle_is_not_modified(tmp_path, calls):
    directory = tmp_path / "v3_en"
    directory.mkdir()
    manifest = directory / "bundle-v3_en.json"
    manifest.write_text("previous validated manifest", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        dispatcher.main(["--v5_ru", "--v3_en", "--out-dir", str(tmp_path)])
    assert exc.value.code == 1
    assert manifest.read_text(encoding="utf-8") == "previous validated manifest"
    assert calls == []


def test_each_successful_export_records_its_manifest(tmp_path, calls, monkeypatch):
    recorded = []
    monkeypatch.setattr(dispatcher, "record_bundle", lambda key, path: recorded.append((key, path)))
    dispatcher.main(["--v5_ru", "--v3_en", "--out-dir", str(tmp_path)])
    assert recorded == [("v5_ru", tmp_path / "v5_ru"), ("v3_en", tmp_path / "v3_en")]

def test_unknown_export_route_fails_before_writing(tmp_path, calls):
    with pytest.raises(ValueError, match="No export strategy"):
        dispatcher.export(["v5_ru", "v99_ru"], tmp_path)
    assert calls == []
    assert list(tmp_path.iterdir()) == []
