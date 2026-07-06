"""Tests for multi-shell DWI merge helpers (Plan 3)."""

from pathlib import Path
from unittest.mock import patch

import numpy as np

from glym.config import GlymConfig, ConvertConfig
from glym.convert import (
    merge_dwi_shells,
    write_b0_series,
    find_shell_series,
    merge_shells_for_subject,
    _post_convert_merge,
)


def _make_shell(write_nifti, dwi_dir, name, bval_line, bvec_lines, nvol):
    nii = write_nifti(np.ones((3, 3, 3, nvol), dtype=np.float32), dwi_dir / f"{name}.nii.gz")
    (dwi_dir / f"{name}.bval").write_text(bval_line + "\n")
    (dwi_dir / f"{name}.bvec").write_text("\n".join(bvec_lines) + "\n")
    (dwi_dir / f"{name}.json").write_text('{"Modality": "%s"}' % name)
    return nii


def test_merge_dwi_shells_pastes_bval_bvec(tmp_path, write_nifti):
    dwi = tmp_path / "dwi"
    s1 = _make_shell(write_nifti, dwi, "B1500", "0 1500",
                     ["0 0.1", "0 0.2", "0 0.3"], 2)
    s2 = _make_shell(write_nifti, dwi, "B3000", "0 3000",
                     ["0 0.4", "0 0.5", "0 0.6"], 2)
    out_prefix = tmp_path / "merged" / "sub-01_dwi"

    with patch("glym.convert.run_command") as mock_cmd:
        out = merge_dwi_shells([s1, s2], out_prefix)

    assert out == Path(str(out_prefix) + ".nii.gz")
    # fslmerge -t called once with both inputs and the output nii
    assert mock_cmd.call_count == 1
    called = mock_cmd.call_args.args[0]
    assert called.startswith("fslmerge -t ")
    assert str(s1) in called and str(s2) in called
    assert str(out) in called
    # pasted bval/bvec written next to the output prefix
    assert Path(str(out_prefix) + ".bval").read_text().strip() == "0 1500 0 3000"
    bvec = Path(str(out_prefix) + ".bvec").read_text().strip().splitlines()
    assert bvec == ["0 0.1 0 0.4", "0 0.2 0 0.5", "0 0.3 0 0.6"]
    # json copied from the first series
    assert Path(str(out_prefix) + ".json").read_text() == '{"Modality": "B1500"}'


def test_merge_dwi_shells_requires_two(tmp_path, write_nifti):
    s1 = write_nifti(np.ones((3, 3, 3, 2)), tmp_path / "B1500.nii.gz")
    with patch("glym.convert.run_command"):
        try:
            merge_dwi_shells([s1], tmp_path / "out")
        except ValueError as e:
            assert "at least 2" in str(e)
        else:
            raise AssertionError("expected ValueError for a single series")


def test_write_b0_series(tmp_path, write_nifti):
    b0 = write_nifti(np.ones((3, 3, 3, 1), dtype=np.float32), tmp_path / "B0.nii.gz")
    out_prefix = tmp_path / "out" / "sub-01_b0"
    out = write_b0_series(b0, out_prefix)
    assert out == Path(str(out_prefix) + ".nii.gz")
    assert out.exists()
    assert Path(str(out_prefix) + ".bval").read_text().strip() == "0"
    assert Path(str(out_prefix) + ".bvec").read_text().strip().splitlines() == ["0", "0", "0"]


def test_find_shell_series_orders_by_pattern(tmp_path, write_nifti):
    d = tmp_path / "dwi"
    write_nifti(np.ones((2, 2, 2)), d / "scan_B3000_1.nii.gz")
    write_nifti(np.ones((2, 2, 2)), d / "scan_B1500_1.nii.gz")
    write_nifti(np.ones((2, 2, 2)), d / "scan_TRACEW.nii.gz")
    found = find_shell_series(d, ["*B1500*", "*B3000*"])
    assert [p.name for p in found] == ["scan_B1500_1.nii.gz", "scan_B3000_1.nii.gz"]


def test_merge_shells_for_subject(tmp_path, write_nifti):
    dwi = tmp_path / "sub-01" / "dwi"
    _make_shell(write_nifti, dwi, "scan_B1500", "0 1500", ["0 0.1", "0 0.2", "0 0.3"], 2)
    _make_shell(write_nifti, dwi, "scan_B3000", "0 3000", ["0 0.4", "0 0.5", "0 0.6"], 2)
    _make_shell(write_nifti, dwi, "scan_B0", "0", ["0", "0", "0"], 1)
    cfg = GlymConfig(
        bids_dir=tmp_path,
        convert=ConvertConfig(
            merge_shells=True,
            shell_series_patterns=["*B1500*", "*B3000*"],
            b0_series_pattern="*B0*",
        ),
    )
    with patch("glym.convert.run_command") as mock_cmd:
        merged = merge_shells_for_subject(cfg, dwi, "sub-01")
    assert merged == Path(str(dwi / "sub-01_dwi") + ".nii.gz")
    assert mock_cmd.call_count == 1
    assert Path(str(dwi / "sub-01_b0") + ".bval").read_text().strip() == "0"


def test_post_convert_merge_gated(tmp_path, write_nifti):
    (tmp_path / "sub-01" / "dwi").mkdir(parents=True)
    off = GlymConfig(bids_dir=tmp_path, convert=ConvertConfig(merge_shells=False))
    with patch("glym.convert.merge_shells_for_subject") as m:
        _post_convert_merge(off)
    m.assert_not_called()

    on = GlymConfig(bids_dir=tmp_path, convert=ConvertConfig(merge_shells=True))
    with patch("glym.convert.merge_shells_for_subject") as m:
        _post_convert_merge(on)
    assert m.call_count == 1
    assert m.call_args.args[2] == "sub-01"
