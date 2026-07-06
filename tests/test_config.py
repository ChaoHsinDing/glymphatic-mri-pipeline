"""Retrofit tests for glym.config JSON parsing and derived paths."""

import json
from pathlib import Path

import pytest

from glym.config import ConfigError, GlymConfig, load_config, parse_config


def _write(tmp_path: Path, data: dict) -> Path:
    p = tmp_path / "config.json"
    p.write_text(json.dumps(data))
    return p


def test_parse_config_requires_bids_dir():
    with pytest.raises(ConfigError, match="Missing required field: bids_dir"):
        parse_config({})


def test_load_config_missing_file(tmp_path):
    with pytest.raises(ConfigError, match="Config file not found"):
        load_config(tmp_path / "nope.json")


def test_load_config_invalid_json(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{ not json ]")
    with pytest.raises(ConfigError, match="Invalid JSON"):
        load_config(bad)


def test_load_config_minimal_defaults(tmp_path):
    bids = tmp_path / "bids"
    cfg = load_config(_write(tmp_path, {"bids_dir": str(bids)}))
    assert isinstance(cfg, GlymConfig)
    assert cfg.bids_dir == bids
    assert cfg.dicom_dir is None
    assert cfg.cores_total == 4
    assert cfg.max_parallel_subjects == 4
    assert cfg.convert.patterns == {"t1": "T1*", "dwi": "DTI*"}
    assert cfg.convert.skip_patterns == ["*TRACEW*"]
    assert cfg.preprocess.cuda is False  # GPU eddy is opt-in
    assert cfg.preprocess.bzero_threshold == 10
    assert cfg.analyze_t1.pvs.enabled is True
    assert cfg.analyze_t1.pvs.threshold is None
    assert cfg.analyze_dwi.fwe.enabled is True
    assert cfg.analyze_dwi.tti.shells == [0, 1500, 3000]
    assert cfg.analyze_dwi.alps.enabled is True
    assert cfg.tool_paths.freesurfer_home is None
    assert cfg.tool_paths.idio_home is None
    assert cfg.exclude_subjects == []


def test_parse_config_overrides_nested_fields(tmp_path):
    bids = tmp_path / "bids"
    cfg = parse_config({
        "bids_dir": str(bids),
        "dicom_dir": str(tmp_path / "dicom"),
        "cores_total": 16,
        "max_parallel_subjects": 2,
        "convert": {"patterns": {"t1": "MPRAGE*", "dwi": "DWI*"},
                    "skip_patterns": ["*DERIVED*"]},
        "preprocess": {"cuda": False, "resize_voxel": 1.0},
        "analyze_t1": {"pvs": {"enabled": False, "threshold": 2.3,
                               "exclude_cerebellum": False}},
        "analyze_dwi": {"tti": {"method": "Isotropic", "shells": [0, 1000]},
                        "alps": {"enabled": False}},
        "exclude_subjects": ["sub-bad*"],
        "tool_paths": {"freesurfer_home": str(tmp_path / "fs"),
                       "idio_home": str(tmp_path / "idio")},
    })
    assert cfg.dicom_dir == tmp_path / "dicom"
    assert cfg.cores_total == 16
    assert cfg.max_parallel_subjects == 2
    assert cfg.convert.patterns == {"t1": "MPRAGE*", "dwi": "DWI*"}
    assert cfg.convert.skip_patterns == ["*DERIVED*"]
    assert cfg.preprocess.cuda is False
    assert cfg.preprocess.resize_voxel == 1.0
    assert cfg.analyze_t1.pvs.enabled is False
    assert cfg.analyze_t1.pvs.threshold == 2.3
    assert cfg.analyze_t1.pvs.exclude_cerebellum is False
    assert cfg.analyze_dwi.tti.method == "Isotropic"
    assert cfg.analyze_dwi.tti.shells == [0, 1000]
    assert cfg.analyze_dwi.alps.enabled is False
    assert cfg.exclude_subjects == ["sub-bad*"]
    assert cfg.tool_paths.freesurfer_home == str(tmp_path / "fs")
    assert cfg.tool_paths.idio_home == str(tmp_path / "idio")


def test_derived_paths(tmp_path):
    bids = tmp_path / "bids"
    cfg = parse_config({"bids_dir": str(bids)})
    assert cfg.derivatives_dir == bids / "derivatives" / "glym"
    assert cfg.logs_dir == bids / "derivatives" / "glym" / "logs"
    assert cfg.subject_dir("sub-07") == bids / "derivatives" / "glym" / "sub-07"


@pytest.mark.parametrize("cores,max_par,n,expected", [
    (8, 4, 2, 4),    # n < max_parallel -> 8 // 2
    (4, 4, 10, 1),   # capped at max_parallel=4 -> 4 // 4
    (16, 4, 4, 4),   # 16 // 4
    (1, 4, 8, 1),    # floors at 1
    (7, 4, 3, 2),    # 7 // 3
])
def test_threads_per_subject(cores, max_par, n, expected):
    cfg = GlymConfig(bids_dir=Path("bids"), cores_total=cores,
                     max_parallel_subjects=max_par)
    assert cfg.threads_per_subject(n) == expected
