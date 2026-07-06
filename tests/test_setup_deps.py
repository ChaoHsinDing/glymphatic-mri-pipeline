"""Tests for glym.setup_deps download-at-setup machinery."""

import hashlib
import json
import os
import tarfile

import pytest

import glym.setup_deps as sd


def _write_manifest(tmp_path, entries):
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps(entries))
    return p


def test_default_manifest_loads_as_list():
    entries = sd.load_manifest(sd.DEFAULT_MANIFEST)
    assert isinstance(entries, list)


def test_load_manifest_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        sd.load_manifest(tmp_path / "nope.json")


def test_load_manifest_rejects_non_list(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text('{"not": "a list"}')
    with pytest.raises(ValueError):
        sd.load_manifest(p)


def test_download_atlases_verifies_checksum(tmp_path, monkeypatch):
    payload = b"atlas-bytes"
    good = hashlib.sha256(payload).hexdigest()
    manifest = _write_manifest(tmp_path, [{
        "name": "demo", "url": "http://example/demo.nii.gz", "sha256": good,
        "size": len(payload), "dest": "demo.nii.gz", "license": "X", "citation": "Y",
    }])

    def fake_dl(url, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(payload)

    monkeypatch.setattr(sd, "_download_file", fake_dl)
    sd.download_atlases(manifest, tmp_path / "cache")
    assert (tmp_path / "cache" / "demo.nii.gz").read_bytes() == payload


def test_download_atlases_checksum_mismatch_raises(tmp_path, monkeypatch):
    manifest = _write_manifest(tmp_path, [{
        "name": "demo", "url": "http://example/demo.nii.gz",
        "sha256": "0" * 64, "size": 3, "dest": "demo.nii.gz",
        "license": "X", "citation": "Y",
    }])
    monkeypatch.setattr(sd, "_download_file",
                        lambda url, dest: (dest.parent.mkdir(parents=True, exist_ok=True),
                                           dest.write_bytes(b"wrong")))
    with pytest.raises(ValueError, match="Checksum mismatch"):
        sd.download_atlases(manifest, tmp_path / "cache")
    assert not (tmp_path / "cache" / "demo.nii.gz").exists()


def test_download_atlases_skips_when_cached(tmp_path, monkeypatch):
    payload = b"cached-bytes"
    good = hashlib.sha256(payload).hexdigest()
    manifest = _write_manifest(tmp_path, [{
        "name": "demo", "url": "http://example/demo.nii.gz", "sha256": good,
        "size": len(payload), "dest": "demo.nii.gz", "license": "X", "citation": "Y",
    }])
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "demo.nii.gz").write_bytes(payload)

    def boom(url, dest):
        raise AssertionError("should not download a valid cached file")

    monkeypatch.setattr(sd, "_download_file", boom)
    sd.download_atlases(manifest, cache)  # no exception -> cached copy accepted


def test_download_idio_returns_cached(tmp_path, monkeypatch):
    idio = tmp_path / "vendor" / "iDIO"
    idio.mkdir(parents=True)
    (idio / "Main.sh").write_text("#!/bin/bash\n")
    monkeypatch.setattr(sd, "_download_file",
                        lambda *a: (_ for _ in ()).throw(AssertionError("no network")))
    result = sd.download_idio(tmp_path)
    assert result == idio


def test_download_idio_no_url_raises(tmp_path, monkeypatch):
    monkeypatch.delenv("GLYM_IDIO_URL", raising=False)
    with pytest.raises(RuntimeError, match="GLYM_IDIO_URL"):
        sd.download_idio(tmp_path)


def test_download_idio_fetches_and_extracts(tmp_path, monkeypatch):
    monkeypatch.setenv("GLYM_IDIO_URL", "http://example/iDIO.tar.gz")
    monkeypatch.setattr(sd, "_download_file",
                        lambda url, dest: (dest.parent.mkdir(parents=True, exist_ok=True),
                                           dest.write_bytes(b"archive")))

    def fake_extract(archive, idio_home):
        idio_home.mkdir(parents=True, exist_ok=True)
        (idio_home / "Main.sh").write_text("#!/bin/bash\n")

    monkeypatch.setattr(sd, "_extract_idio", fake_extract)
    result = sd.download_idio(tmp_path)
    assert (result / "Main.sh").exists()
    assert result == tmp_path / "vendor" / "iDIO"


def test_extract_idio_real_targz(tmp_path):
    # Build a small real .tar.gz containing iDIO-master/Main.sh (no monkeypatch).
    src_dir = tmp_path / "src" / "iDIO-master"
    src_dir.mkdir(parents=True)
    (src_dir / "Main.sh").write_text("#!/bin/bash\necho iDIO\n")
    archive = tmp_path / "iDIO.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        tf.add(src_dir, arcname="iDIO-master")

    idio_home = tmp_path / "vendor" / "iDIO"
    sd._extract_idio(archive, idio_home)
    assert (idio_home / "Main.sh").exists()
    assert (idio_home / "Main.sh").read_text().startswith("#!/bin/bash")


def test_discover_tool_paths_all_absent(tmp_path, monkeypatch):
    for var in ("FSLDIR", "FREESURFER_HOME", "iDIO_HOME"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(sd.shutil, "which", lambda c: None)
    monkeypatch.setenv("GLYM_CACHE_DIR", str(tmp_path / "empty"))
    paths = sd.discover_tool_paths()
    assert set(paths) == {"fsldir", "freesurfer_home", "qit", "dcm2niix", "idio_home"}
    assert all(v is None for v in paths.values())


def test_discover_tool_paths_from_env_and_which(tmp_path, monkeypatch):
    fsl = tmp_path / "fsl"
    fsl.mkdir()
    fs = tmp_path / "fs"
    fs.mkdir()
    monkeypatch.setenv("FSLDIR", str(fsl))
    monkeypatch.setenv("FREESURFER_HOME", str(fs))
    monkeypatch.delenv("iDIO_HOME", raising=False)
    monkeypatch.setenv("GLYM_CACHE_DIR", str(tmp_path / "empty"))
    monkeypatch.setattr(sd.shutil, "which",
                        lambda c: "/usr/bin/" + c if c in ("qit", "dcm2niix") else None)
    paths = sd.discover_tool_paths()
    assert paths["fsldir"] == str(fsl)
    assert paths["freesurfer_home"] == str(fs)
    assert paths["qit"] == "/usr/bin/qit"
    assert paths["dcm2niix"] == "/usr/bin/dcm2niix"
    assert paths["idio_home"] is None


def test_discover_idio_home_from_cache(tmp_path, monkeypatch):
    monkeypatch.delenv("iDIO_HOME", raising=False)
    cache = tmp_path / "cache"
    idio = cache / "vendor" / "iDIO"
    idio.mkdir(parents=True)
    (idio / "Main.sh").write_text("#!/bin/bash\n")
    monkeypatch.setenv("GLYM_CACHE_DIR", str(cache))
    monkeypatch.setattr(sd.shutil, "which", lambda c: None)
    for var in ("FSLDIR", "FREESURFER_HOME"):
        monkeypatch.delenv(var, raising=False)
    assert sd.discover_tool_paths()["idio_home"] == str(idio)


def test_run_setup_orchestrates(tmp_path, monkeypatch):
    idio = tmp_path / "vendor" / "iDIO"
    captured = {}

    monkeypatch.setattr(sd, "download_idio", lambda cache: idio)

    def fake_atlases(manifest, cache):
        captured["manifest"] = manifest
    monkeypatch.setattr(sd, "download_atlases", fake_atlases)
    monkeypatch.setattr(sd, "discover_tool_paths",
                        lambda: {"fsldir": "/opt/fsl", "freesurfer_home": None,
                                 "qit": None, "dcm2niix": "/usr/bin/dcm2niix",
                                 "idio_home": None})

    paths = sd.run_setup(tmp_path)
    assert captured["manifest"] == sd.DEFAULT_MANIFEST   # fetches the bundled manifest
    assert paths["idio_home"] == str(idio)     # run_setup overrides with the fetched iDIO
    assert paths["fsldir"] == "/opt/fsl"
    assert os.environ["iDIO_HOME"] == str(idio)


def test_download_file_cleans_partial_on_failure(tmp_path, monkeypatch):
    # A mid-stream failure must not leave a partial dest (nor a stray .part) behind.
    dest = tmp_path / "sub" / "demo.nii.gz"

    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(sd.urllib.request, "urlopen",
                        lambda url, timeout=None: FakeResp())

    def boom(src, out):
        out.write(b"partial-bytes")
        raise OSError("connection reset mid-download")

    monkeypatch.setattr(sd.shutil, "copyfileobj", boom)

    with pytest.raises(OSError):
        sd._download_file("http://example/demo.nii.gz", dest)
    assert not dest.exists()
    assert not (dest.parent / "demo.nii.gz.part").exists()
