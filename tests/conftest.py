import pytest


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    monkeypatch.setenv("JEPA_WORK", str(tmp_path / "work"))
    monkeypatch.setenv("JEPA_RESULTS", str(tmp_path / "results"))
    return tmp_path
