"""Tests for arterial-territory regional analysis."""

from pathlib import Path
from unittest.mock import patch

import numpy as np

from glym.config import GlymConfig, AnalyzeDWIConfig, RegionalConfig
from glym.regional import (
    RegionalResult,
    warp_atlas_to_subject,
    build_territory_masks,
    aggregate_territory_stats,
    run_regional,
)


def test_warp_atlas_to_subject_builds_command(tmp_path, write_nifti):
    atlas = write_nifti(np.zeros((4, 4, 4), dtype=np.int16), tmp_path / "atlas.nii.gz")
    t1 = write_nifti(np.zeros((4, 4, 4), dtype=np.float32), tmp_path / "brain.nii.gz")
    fs_dir = tmp_path / "recon"
    (fs_dir / "mri" / "transforms").mkdir(parents=True)
    (fs_dir / "mri" / "transforms" / "talairach.xfm").write_text("xfm\n")
    out_dir = tmp_path / "regional"

    with patch("glym.regional.run_command") as mock_cmd:
        out = warp_atlas_to_subject(atlas, t1, fs_dir, out_dir)

    assert out == out_dir / "atlas_in_subject.nii.gz"
    cmd = mock_cmd.call_args.args[0]
    assert "mri_vol2vol" in cmd
    assert str(atlas) in cmd
    assert str(t1) in cmd
    assert "talairach.xfm" in cmd
    assert "--inv" in cmd
    assert "nearest" in cmd
    assert str(out) in cmd


def test_build_territory_masks_label_ranges(tmp_path, write_nifti):
    # Labels: 2 -> ACA(1-4), 10 -> MCA(5-16), 20 -> PCA(17-24), 0 -> background
    atlas = np.zeros((2, 2, 2), dtype=np.int16)
    atlas[0, 0, 0] = 2
    atlas[0, 0, 1] = 10
    atlas[0, 1, 0] = 20
    atlas_path = write_nifti(atlas, tmp_path / "atlas_in_subject.nii.gz")

    masks = build_territory_masks(
        atlas_path, ["ACA", "MCA", "PCA", "WholeBrain"], tmp_path / "masks"
    )
    import nibabel as nib
    assert nib.load(str(masks["ACA"])).get_fdata().sum() == 1
    assert nib.load(str(masks["MCA"])).get_fdata().sum() == 1
    assert nib.load(str(masks["PCA"])).get_fdata().sum() == 1
    assert nib.load(str(masks["WholeBrain"])).get_fdata().sum() == 3


def test_build_territory_masks_unknown_raises(tmp_path, write_nifti):
    atlas_path = write_nifti(np.zeros((2, 2, 2), dtype=np.int16), tmp_path / "a.nii.gz")
    try:
        build_territory_masks(atlas_path, ["Cerebellum"], tmp_path / "masks")
    except ValueError as e:
        assert "Cerebellum" in str(e)
    else:
        raise AssertionError("expected ValueError for an unknown territory")


def test_aggregate_territory_stats_mean_and_volume(tmp_path, write_nifti):
    metric = np.zeros((2, 2, 2), dtype=np.float32)
    metric[0, 0, 0] = 4.0
    metric[0, 0, 1] = 6.0
    metric_path = write_nifti(metric, tmp_path / "FW_F.nii.gz")

    m = np.zeros((2, 2, 2), dtype=np.uint8)
    m[0, 0, 0] = 1
    m[0, 0, 1] = 1
    aca = write_nifti(m, tmp_path / "ACA_mask.nii.gz")

    stats = aggregate_territory_stats(metric_path, {"ACA": aca})
    assert stats["ACA"]["volume"] == 2
    assert stats["ACA"]["mean"] == 5.0


def test_aggregate_territory_stats_lesion_exclusion(tmp_path, write_nifti):
    metric = np.ones((2, 2, 2), dtype=np.float32)
    metric_path = write_nifti(metric, tmp_path / "FW_F.nii.gz")
    m = np.ones((2, 2, 2), dtype=np.uint8)
    terr = write_nifti(m, tmp_path / "ACA_mask.nii.gz")
    lesion = np.zeros((2, 2, 2), dtype=np.uint8)
    lesion[0, 0, 0] = 1
    lesion_path = write_nifti(lesion, tmp_path / "lesion.nii.gz")

    stats = aggregate_territory_stats(metric_path, {"ACA": terr}, lesion_mask=lesion_path)
    assert stats["ACA"]["volume"] == 7  # 8 voxels minus 1 lesion voxel


def test_aggregate_territory_stats_empty_mask_nan(tmp_path, write_nifti):
    metric_path = write_nifti(np.ones((2, 2, 2), dtype=np.float32), tmp_path / "FW_F.nii.gz")
    empty = write_nifti(np.zeros((2, 2, 2), dtype=np.uint8), tmp_path / "ACA_mask.nii.gz")
    stats = aggregate_territory_stats(metric_path, {"ACA": empty})
    assert stats["ACA"]["volume"] == 0
    assert np.isnan(stats["ACA"]["mean"])


def test_run_regional_orchestration(tmp_path, write_nifti, monkeypatch):
    deriv = tmp_path / "derivatives" / "glym"
    subj = "sub-01"
    subj_dir = deriv / subj

    # Metric maps expected by run_regional (FW_F under fwe/, PVS under pvs/)
    write_nifti(np.ones((2, 2, 2), dtype=np.float32), subj_dir / "fwe" / "FW_F.nii.gz")

    # FreeSurfer recon inputs the precheck requires (warp is stubbed, so dummies suffice)
    recon_mri = subj_dir / "freesurfer" / "recon" / "mri"
    (recon_mri / "transforms").mkdir(parents=True)
    (recon_mri / "brain.mgz").write_bytes(b"\x00")
    (recon_mri / "transforms" / "talairach.xfm").write_text("1 0 0 0\n")

    atlas = np.zeros((2, 2, 2), dtype=np.int16)
    atlas[0, 0, 0] = 2   # ACA
    atlas[0, 0, 1] = 10  # MCA
    atlas_path = write_nifti(atlas, tmp_path / "atlas.nii.gz")

    cfg = GlymConfig(
        bids_dir=tmp_path,
        analyze_dwi=AnalyzeDWIConfig(
            regional=RegionalConfig(
                enabled=True,
                atlas_file=str(atlas_path),
                territories=["ACA", "MCA", "WholeBrain"],
                metrics=["FW_F"],
            )
        ),
    )

    # Warp is an external tool call — stub it to copy the atlas into subject space
    def fake_warp(atlas_file, t1, fs_dir, out_dir):
        import shutil
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        dst = out_dir / "atlas_in_subject.nii.gz"
        shutil.copy(str(atlas_file), str(dst))
        return dst

    monkeypatch.setattr("glym.regional.warp_atlas_to_subject", fake_warp)

    result = run_regional(subj, cfg, deriv)

    assert isinstance(result, RegionalResult)
    assert result.subject == "sub-01"
    assert set(result.territory_stats["FW_F"].keys()) == {"ACA", "MCA", "WholeBrain"}
    assert result.territory_stats["FW_F"]["ACA"]["volume"] == 1
    assert result.territory_stats["FW_F"]["WholeBrain"]["volume"] == 2
    assert set(result.masks.keys()) == {"ACA", "MCA", "WholeBrain"}

    # Stats must be persisted to disk (not just returned in memory)
    import json as _json
    stats_json = deriv / subj / "regional" / "regional_stats.json"
    stats_csv = deriv / subj / "regional" / "regional_stats.csv"
    assert stats_json.exists() and stats_csv.exists()
    assert set(result.stats_files) == {str(stats_json), str(stats_csv)}
    loaded = _json.loads(stats_json.read_text())
    assert loaded["FW_F"]["ACA"]["volume"] == 1
    assert "metric,territory,mean,volume" in stats_csv.read_text()


def test_run_regional_requires_freesurfer_recon(tmp_path, write_nifti):
    # atlas is set but the FreeSurfer recon is absent -> clear FileNotFoundError
    atlas_path = write_nifti(np.zeros((2, 2, 2), dtype=np.int16), tmp_path / "atlas.nii.gz")
    deriv = tmp_path / "derivatives" / "glym"
    cfg = GlymConfig(
        bids_dir=tmp_path,
        analyze_dwi=AnalyzeDWIConfig(
            regional=RegionalConfig(enabled=True, atlas_file=str(atlas_path))
        ),
    )
    try:
        run_regional("sub-01", cfg, deriv)
    except FileNotFoundError as e:
        assert "recon" in str(e).lower()
    else:
        raise AssertionError("expected FileNotFoundError when the recon is missing")


def test_run_regional_requires_atlas(tmp_path):
    cfg = GlymConfig(
        bids_dir=tmp_path,
        analyze_dwi=AnalyzeDWIConfig(
            regional=RegionalConfig(enabled=True, atlas_file=None)
        ),
    )
    try:
        run_regional("sub-01", cfg, tmp_path / "deriv")
    except ValueError as e:
        assert "atlas_file" in str(e)
    else:
        raise AssertionError("expected ValueError when atlas_file is unset")


def test_analyze_subject_wires_regional(tmp_path, write_nifti, monkeypatch):
    import glym.analyze_dwi as adwi
    from glym.validate import SubjectCapabilities, DWIInfo
    from glym.regional import RegionalResult

    subj_path = tmp_path / "bids" / "sub-01"
    subj_path.mkdir(parents=True)
    cfg = GlymConfig(
        bids_dir=tmp_path / "bids",
        analyze_dwi=AnalyzeDWIConfig(regional=RegionalConfig(enabled=True)),
    )
    # Disable fwe/tti/alps for this focused test
    cfg.analyze_dwi.fwe.enabled = False
    cfg.analyze_dwi.tti.enabled = False
    cfg.analyze_dwi.alps.enabled = False

    pre = cfg.subject_dir("sub-01") / "preprocess"
    write_nifti(np.ones((3, 3, 3, 3), dtype=np.float32), pre / "dwi_preprocessed.nii.gz")
    (pre / "dwi_preprocessed.bval").write_text("0 1500 3000\n")
    (pre / "dwi_preprocessed.bvec").write_text("0 0.1 0.2\n0 0.3 0.4\n0 0.5 0.6\n")
    write_nifti(np.ones((3, 3, 3), dtype=np.uint8), pre / "T1w_mask_inDWIspace.nii.gz")

    caps = SubjectCapabilities(
        subject_id="sub-01",
        subject_path=subj_path,
        dwi=DWIInfo(num_shells=2),
    )

    def fake_run_regional(subject, config, deriv_dir):
        return RegionalResult(subject=subject, territory_stats={}, masks={"ACA": "/x/ACA.nii.gz"})

    monkeypatch.setattr("glym.regional.run_regional", fake_run_regional)

    result = adwi.analyze_subject(subj_path, threads=1, config=cfg, capabilities=caps)
    assert result.analyses["regional"].status == "completed"
    assert result.analyses["regional"].outputs == ["/x/ACA.nii.gz"]
