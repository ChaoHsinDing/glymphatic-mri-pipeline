"""Download-at-setup: fetch iDIO + atlases (checksum-verified) and discover tool paths."""

import hashlib
import json
import os
import shutil
import tarfile
import urllib.request
from pathlib import Path
from typing import Optional

from .utils.logging import get_logger

DEFAULT_MANIFEST = Path(__file__).parent / "data" / "atlases" / "manifest.json"
DOWNLOAD_TIMEOUT = 60


def _cache_dir(cache_dir: Optional[Path] = None) -> Path:
    """Resolve the download cache dir: explicit arg > GLYM_CACHE_DIR > ~/.cache/glym."""
    if cache_dir is not None:
        return Path(cache_dir)
    return Path(os.environ.get("GLYM_CACHE_DIR", str(Path.home() / ".cache" / "glym")))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_file(url: str, dest: Path) -> None:
    """Download url -> dest atomically (stream to .part, rename on success)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT) as resp, open(tmp, "wb") as out:
            shutil.copyfileobj(resp, out)
        tmp.replace(dest)
    finally:
        # On any failure the partial .part is removed; on success it was renamed away.
        if tmp.exists():
            tmp.unlink()


def load_manifest(path: Path) -> list:
    """Load and shape-check the atlas manifest (a JSON array of entry dicts)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    with open(path) as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Manifest must be a JSON array of entries: {path}")
    return data


def download_atlases(manifest_path: Path, cache_dir: Path) -> None:
    """Download every manifest atlas into cache_dir, verifying sha256."""
    logger = get_logger()
    cache_dir = Path(cache_dir)
    for entry in load_manifest(manifest_path):
        dest = cache_dir / entry["dest"]
        if dest.exists() and _sha256(dest) == entry["sha256"]:
            logger.info(f"  Atlas cached: {entry['name']}")
            continue
        logger.info(f"  Downloading atlas: {entry['name']} <- {entry['url']}")
        _download_file(entry["url"], dest)
        actual = _sha256(dest)
        if actual != entry["sha256"]:
            if dest.exists():
                dest.unlink()
            raise ValueError(
                f"Checksum mismatch for {entry['name']}: expected {entry['sha256']}, "
                f"got {actual}. Download manually from {entry['url']}."
            )


def _extract_idio(archive: Path, idio_home: Path) -> None:
    """Extract a .tar.gz iDIO archive so that idio_home/Main.sh exists."""
    staging = idio_home.parent / "_idio_extract"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tf:
        names = tf.getnames()
        try:
            tf.extractall(staging, filter="data")
        except TypeError:
            # Interpreters without the PEP 706 `filter` backport (<3.8.17/3.9.17/
            # 3.10.12/3.11.4, <3.12) don't accept the kwarg; fall back plainly.
            tf.extractall(staging)
    top = staging / names[0].split("/")[0] if names else staging
    src = top if (top / "Main.sh").exists() else staging
    if idio_home.exists():
        shutil.rmtree(idio_home)
    shutil.move(str(src), str(idio_home))
    shutil.rmtree(staging, ignore_errors=True)


def download_idio(cache_dir: Path) -> Path:
    """Ensure iDIO is present under cache_dir/vendor/iDIO; return its path (iDIO_HOME)."""
    logger = get_logger()
    cache_dir = Path(cache_dir)
    idio_home = cache_dir / "vendor" / "iDIO"
    if (idio_home / "Main.sh").exists():
        logger.info(f"  iDIO already present: {idio_home}")
        return idio_home
    url = os.environ.get("GLYM_IDIO_URL")
    if not url:
        raise RuntimeError(
            "iDIO source is not configured. Set GLYM_IDIO_URL to the upstream iDIO "
            f"release archive (.tar.gz), or place iDIO at {idio_home}. "
            "See THIRD_PARTY.md for the iDIO citation."
        )
    archive = cache_dir / "vendor" / "iDIO.tar.gz"
    logger.info(f"  Downloading iDIO <- {url}")
    _download_file(url, archive)
    _extract_idio(archive, idio_home)
    if not (idio_home / "Main.sh").exists():
        raise RuntimeError(f"iDIO archive extracted but Main.sh not found under {idio_home}")
    return idio_home


def _discover_idio_home() -> Optional[Path]:
    """Locate iDIO via iDIO_HOME env var or the download cache (no hardcoded paths)."""
    env = os.environ.get("iDIO_HOME")
    if env and (Path(env) / "Main.sh").exists():
        return Path(env)
    cached = _cache_dir() / "vendor" / "iDIO"
    if (cached / "Main.sh").exists():
        return cached
    return None


def discover_tool_paths() -> dict:
    """Detect tool locations from env vars + PATH. Values are None when absent."""
    paths = {"fsldir": None, "freesurfer_home": None,
             "qit": None, "dcm2niix": None, "idio_home": None}
    fsldir = os.environ.get("FSLDIR")
    if fsldir and Path(fsldir).exists():
        paths["fsldir"] = fsldir
    fs_home = os.environ.get("FREESURFER_HOME")
    if fs_home and Path(fs_home).exists():
        paths["freesurfer_home"] = fs_home
    qit = shutil.which("qit")
    if qit:
        paths["qit"] = qit
    dcm = shutil.which("dcm2niix")
    if dcm:
        paths["dcm2niix"] = dcm
    idio = _discover_idio_home()
    if idio:
        paths["idio_home"] = str(idio)
    return paths


def run_setup(cache_dir: Optional[Path] = None) -> dict:
    """Download iDIO + atlases, then discover tool paths. Returns the paths dict."""
    logger = get_logger()
    cache = _cache_dir(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    logger.info(f"glym setup: cache dir {cache}")
    idio_home = download_idio(cache)
    os.environ["iDIO_HOME"] = str(idio_home)
    download_atlases(DEFAULT_MANIFEST, cache)
    paths = discover_tool_paths()
    paths["idio_home"] = str(idio_home)
    logger.info("Discovered tool paths:")
    for key, value in paths.items():
        logger.info(f"  {key}: {value}")
    return paths
