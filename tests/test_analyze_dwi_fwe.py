"""Tests for FWE median_otsu fallback and ALPS EA_HOME export (Plan 3)."""

from pathlib import Path
from unittest.mock import patch

import numpy as np

import glym.analyze_dwi as adwi
from glym.analyze_dwi import _median_otsu_mask, run_fwe, run_alps, analyze_subject
from glym.config import GlymConfig
from glym.validate import SubjectCapabilities, DWIInfo


class _FakeFit:
    def __init__(self, shape):
        z = np.zeros(shape, dtype=np.float32)
        self.fa = z
        self.md = z
        self.ad = z
        self.rd = z
        self.f = z


class _FakeFWModel:
    def __init__(self, gtab):
        self.gtab = gtab

    def fit(self, data, mask=None):
        return _FakeFit(data.shape[:3])


def _write_dwi(write_nifti, tmp_path):
    dwi = write_nifti(np.ones((3, 3, 3, 3), dtype=np.float32), tmp_path / "dwi.nii.gz")
    (tmp_path / "dwi.bval").write_text("0 1500 3000\n")
    # Unit bvecs required by dipy's real gradient_table validation (b0 row is
    # exempt): direction 1 = (1,0,0), direction 2 = (0,1,0).
    (tmp_path / "dwi.bvec").write_text("0 0 0\n1 0 0\n0 1 0\n")
    return dwi, tmp_path / "dwi.bval", tmp_path / "dwi.bvec"


def test_median_otsu_mask_uses_reference_params(tmp_path):
    data = np.ones((4, 4, 4, 3), dtype=np.float32)
    captured = {}

    def fake_median_otsu(d, **kwargs):
        captured.update(kwargs)
        return d, np.ones(d.shape[:3], dtype=bool)

    with patch("dipy.segment.mask.median_otsu", side_effect=fake_median_otsu):
        mask = _median_otsu_mask(data, radius=4, numpass=2, dilate=1)

    assert mask.shape == (4, 4, 4)
    assert captured["vol_idx"] == [0, 1]
    assert captured["median_radius"] == 4
    assert captured["numpass"] == 2
    assert captured["autocrop"] is False
    assert captured["dilate"] == 1


def test_run_fwe_uses_provided_mask(tmp_path, write_nifti):
    dwi, bval, bvec = _write_dwi(write_nifti, tmp_path)
    mask = write_nifti(np.ones((3, 3, 3), dtype=np.uint8), tmp_path / "mask.nii.gz")
    with patch("dipy.reconst.fwdti.FreeWaterTensorModel", _FakeFWModel), \
         patch("glym.analyze_dwi._median_otsu_mask") as fallback:
        out = run_fwe(dwi, bval, bvec, mask, tmp_path / "fwe")
    fallback.assert_not_called()
    assert Path(out["FW_F"]).exists()


def test_run_fwe_falls_back_to_median_otsu(tmp_path, write_nifti):
    dwi, bval, bvec = _write_dwi(write_nifti, tmp_path)
    with patch("dipy.reconst.fwdti.FreeWaterTensorModel", _FakeFWModel), \
         patch("glym.analyze_dwi._median_otsu_mask",
               return_value=np.ones((3, 3, 3), dtype=bool)) as fallback:
        out = run_fwe(dwi, bval, bvec, None, tmp_path / "fwe",
                      mask_fallback="median_otsu",
                      median_otsu_radius=3, median_otsu_numpass=1, median_otsu_dilate=2)
    fallback.assert_called_once()
    args, kwargs = fallback.call_args
    # (data, radius, numpass, dilate) — radius/numpass/dilate forwarded from config
    assert args[1:] == (3, 1, 2)
    assert Path(out["FW_F"]).exists()


def test_run_fwe_no_mask_and_no_fallback_raises(tmp_path, write_nifti):
    dwi, bval, bvec = _write_dwi(write_nifti, tmp_path)
    with patch("dipy.reconst.fwdti.FreeWaterTensorModel", _FakeFWModel):
        try:
            run_fwe(dwi, bval, bvec, None, tmp_path / "fwe", mask_fallback="none")
        except ValueError as e:
            assert "mask" in str(e).lower()
        else:
            raise AssertionError("expected ValueError when no mask and fallback='none'")


def test_run_alps_exports_ea_home(tmp_path, write_nifti, monkeypatch):
    fa_dir = tmp_path / "dtifit"
    fa = write_nifti(np.ones((3, 3, 3), dtype=np.float32), fa_dir / "FA.nii.gz")
    write_nifti(np.ones((3, 3, 3), dtype=np.float32), fa_dir / "Process_tensor.nii.gz")
    idio_home = tmp_path / "idio"
    (idio_home / "ALPS").mkdir(parents=True)
    (idio_home / "ALPS" / "11_regFA_CalALPS.sh").write_text("#!/bin/bash\n")
    monkeypatch.delenv("iDIO_HOME", raising=False)

    with patch("glym.analyze_dwi.run_command") as mock_cmd:
        run_alps(fa, tmp_path / "alps", idio_home=idio_home)

    assert mock_cmd.call_count == 1
    env = mock_cmd.call_args.kwargs.get("env")
    assert env is not None
    assert env["EA_HOME"] == str(idio_home / "ALPS")


def test_run_alps_no_idio_home_returns_error(tmp_path, write_nifti, monkeypatch):
    fa_dir = tmp_path / "dtifit"
    fa = write_nifti(np.ones((3, 3, 3), dtype=np.float32), fa_dir / "FA.nii.gz")
    write_nifti(np.ones((3, 3, 3), dtype=np.float32), fa_dir / "Process_tensor.nii.gz")
    monkeypatch.delenv("iDIO_HOME", raising=False)
    out = run_alps(fa, tmp_path / "alps", idio_home=None)
    assert "error" in out
    assert "iDIO_HOME" in out["error"]


def test_analyze_subject_runs_fwe_without_mask(tmp_path, write_nifti, monkeypatch):
    # BIDS subject path (only .name is used by analyze_subject)
    subj_path = tmp_path / "bids" / "sub-01"
    subj_path.mkdir(parents=True)
    cfg = GlymConfig(bids_dir=tmp_path / "bids")

    # Preprocessed DWI under derivatives, with NO T1w mask present
    pre = cfg.subject_dir("sub-01") / "preprocess"
    write_nifti(np.ones((3, 3, 3, 3), dtype=np.float32), pre / "dwi_preprocessed.nii.gz")
    (pre / "dwi_preprocessed.bval").write_text("0 1500 3000\n")
    (pre / "dwi_preprocessed.bvec").write_text("0 0.1 0.2\n0 0.3 0.4\n0 0.5 0.6\n")

    caps = SubjectCapabilities(
        subject_id="sub-01",
        subject_path=subj_path,
        dwi=DWIInfo(num_shells=2),
        can_run_fwe=True,
        can_run_tti=False,
        can_run_alps=False,
    )

    recorded = {}

    def fake_run_fwe(dwi_file, bval_file, bvec_file, mask_file, output_dir, **kwargs):
        recorded["mask_file"] = mask_file
        recorded["mask_fallback"] = kwargs.get("mask_fallback")
        return {"FW_F": str(output_dir / "FW_F.nii.gz")}

    monkeypatch.setattr(adwi, "run_fwe", fake_run_fwe)

    result = analyze_subject(subj_path, threads=1, config=cfg, capabilities=caps)

    assert recorded["mask_file"] is None
    assert recorded["mask_fallback"] == "median_otsu"
    assert result.analyses["fwe"].status == "completed"
