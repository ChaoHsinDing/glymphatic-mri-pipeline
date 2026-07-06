"""De-hardcoding tests: no /mnt fallbacks; iDIO resolved via env/discovery."""

import inspect
from pathlib import Path

import pytest

import glym.preprocess as preprocess
import glym.setup_deps as setup_deps
from glym.config import GlymConfig, ToolPaths


def _config(tmp_path):
    return GlymConfig(bids_dir=tmp_path / "bids", tool_paths=ToolPaths())


def test_no_mnt_literal_in_preprocess_source():
    banned_path = "/" + "mnt" + "/"
    assert banned_path not in inspect.getsource(preprocess)


def test_get_idio_home_uses_discovery(tmp_path, monkeypatch):
    idio = tmp_path / "iDIO"
    idio.mkdir()
    (idio / "Main.sh").write_text("#!/bin/bash\n")
    monkeypatch.setattr(setup_deps, "discover_tool_paths",
                        lambda: {"idio_home": str(idio)})
    assert preprocess.get_idio_home(_config(tmp_path)) == idio


def test_get_idio_home_raises_when_absent(tmp_path, monkeypatch):
    monkeypatch.setattr(setup_deps, "discover_tool_paths", lambda: {"idio_home": None})
    monkeypatch.setattr(preprocess.Path, "home", staticmethod(lambda: tmp_path / "empty_home"))
    with pytest.raises(ValueError, match="iDIO not found"):
        preprocess.get_idio_home(_config(tmp_path))
