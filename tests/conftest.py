"""Shared fixtures for the glym core test suite.

Pins the working-tree ``glym`` package ahead of any pip-installed copy and
provides a BIDS-subject factory used by the validate tests, plus a small
synthetic-NIfTI helper used elsewhere in the suite. No external neuroimaging
tools are invoked; NIfTI fixtures are built in-memory with nibabel.
"""

import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

# Ensure the working-tree package (glym/glym) shadows any installed copy.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Default b-value layout: 2 b0 volumes, a b=1000 shell (6 dirs) and a b=2000
# shell (6 dirs) -> multi-shell, 12 directions, ALPS-eligible.
_DEFAULT_BVALS = (0, 0, 1000, 1000, 1000, 1000, 1000, 1000,
                  2000, 2000, 2000, 2000, 2000, 2000)


@pytest.fixture
def write_nifti():
    """Return a helper that writes a small synthetic NIfTI and returns its path.

    Usage: ``p = write_nifti(np.ones((4, 4, 4)), tmp_path / "x.nii.gz")``.
    """
    def _write(data, path, affine=None):
        affine = np.eye(4) if affine is None else affine
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(np.asarray(data), affine), str(path))
        return path

    return _write


def _write_dwi(dwi_dir: Path, subject_id: str, bvals) -> None:
    dwi_dir.mkdir(parents=True, exist_ok=True)
    n = len(bvals)
    (dwi_dir / f"{subject_id}_dwi.bval").write_text(
        " ".join(str(int(b)) for b in bvals)
    )
    bvec = "\n".join(" ".join("0" for _ in range(n)) for _ in range(3))
    (dwi_dir / f"{subject_id}_dwi.bvec").write_text(bvec)
    data = np.zeros((4, 4, 4, n), dtype=np.float32)
    nib.save(nib.Nifti1Image(data, np.eye(4)),
             str(dwi_dir / f"{subject_id}_dwi.nii.gz"))


def _write_dwi_json(dwi_dir: Path, subject_id: str, pe_dir: str) -> None:
    (dwi_dir / f"{subject_id}_dwi.json").write_text(
        json.dumps({"PhaseEncodingDirection": pe_dir})
    )


def _write_t1(anat_dir: Path, subject_id: str, zooms) -> None:
    anat_dir.mkdir(parents=True, exist_ok=True)
    affine = np.diag([float(zooms[0]), float(zooms[1]), float(zooms[2]), 1.0])
    img = nib.Nifti1Image(np.zeros((4, 4, 4), dtype=np.float32), affine)
    img.header.set_zooms((float(zooms[0]), float(zooms[1]), float(zooms[2])))
    nib.save(img, str(anat_dir / f"{subject_id}_T1w.nii.gz"))


@pytest.fixture
def make_bids_subject(tmp_path):
    """Return a factory that writes a BIDS subject dir and returns its Path."""

    def _make(subject_id="sub-01", bvals=_DEFAULT_BVALS, t1_zooms=(1.0, 1.0, 1.0),
              pe_dir="j-", with_dwi=True, with_t1=True):
        subj = tmp_path / subject_id
        subj.mkdir(parents=True, exist_ok=True)
        if with_dwi:
            _write_dwi(subj / "dwi", subject_id, list(bvals))
            if pe_dir is not None:
                _write_dwi_json(subj / "dwi", subject_id, pe_dir)
        if with_t1:
            _write_t1(subj / "anat", subject_id, t1_zooms)
        return subj

    return _make
