"""Tests for the generalized-analysis config fields."""

from glym.config import (
    RegionalConfig,
    FWEConfig,
    TTIConfig,
    ConvertConfig,
    AnalyzeDWIConfig,
    parse_config,
)


def test_tti_config_default_disabled():
    # TTI needs QIT (an optional external tool), so it is opt-in by default.
    assert TTIConfig().enabled is False
    assert AnalyzeDWIConfig().tti.enabled is False


def test_regional_config_defaults():
    rc = RegionalConfig()
    assert rc.enabled is False
    assert rc.atlas_file is None
    assert rc.territories == ["ACA", "MCA", "PCA", "WholeBrain"]
    assert rc.lesion_mask_dir is None
    assert rc.metrics == ["PVS", "FW_F", "FW_AD", "FW_MD"]


def test_fwe_config_fallback_defaults():
    fwe = FWEConfig()
    assert fwe.enabled is True
    assert fwe.mask_fallback == "median_otsu"
    assert fwe.median_otsu_radius == 4
    assert fwe.median_otsu_numpass == 2
    assert fwe.median_otsu_dilate == 1


def test_convert_config_multishell_defaults():
    cc = ConvertConfig()
    assert cc.merge_shells is False
    assert cc.shell_series_patterns == []
    assert cc.b0_series_pattern is None


def test_analyze_dwi_has_regional():
    adc = AnalyzeDWIConfig()
    assert isinstance(adc.regional, RegionalConfig)
    assert adc.regional.enabled is False


def test_parse_config_overrides_new_fields(tmp_path):
    data = {
        "bids_dir": str(tmp_path),
        "convert": {
            "merge_shells": True,
            "shell_series_patterns": ["*B1500*", "*B3000*"],
            "b0_series_pattern": "*B0*",
        },
        "analyze_dwi": {
            "fwe": {
                "mask_fallback": "none",
                "median_otsu_radius": 3,
                "median_otsu_numpass": 1,
                "median_otsu_dilate": 2,
            },
            "regional": {
                "enabled": True,
                "atlas_file": "/somewhere/atlas.nii.gz",
                "territories": ["ACA", "WholeBrain"],
                "lesion_mask_dir": "/somewhere/lesions",
                "metrics": ["FW_F"],
            },
        },
    }
    cfg = parse_config(data)
    assert cfg.convert.merge_shells is True
    assert cfg.convert.shell_series_patterns == ["*B1500*", "*B3000*"]
    assert cfg.convert.b0_series_pattern == "*B0*"
    assert cfg.analyze_dwi.fwe.mask_fallback == "none"
    assert cfg.analyze_dwi.fwe.median_otsu_radius == 3
    assert cfg.analyze_dwi.fwe.median_otsu_numpass == 1
    assert cfg.analyze_dwi.fwe.median_otsu_dilate == 2
    assert cfg.analyze_dwi.regional.enabled is True
    assert cfg.analyze_dwi.regional.atlas_file == "/somewhere/atlas.nii.gz"
    assert cfg.analyze_dwi.regional.territories == ["ACA", "WholeBrain"]
    assert cfg.analyze_dwi.regional.lesion_mask_dir == "/somewhere/lesions"
    assert cfg.analyze_dwi.regional.metrics == ["FW_F"]
