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
