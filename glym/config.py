"""Configuration loading and validation for glym."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List, Dict, Any


class ConfigError(Exception):
    """Raised when configuration is invalid."""
    pass


@dataclass
class ConvertConfig:
    """Configuration for DICOM to BIDS conversion."""
    patterns: Dict[str, str] = field(default_factory=lambda: {"t1": "T1*", "dwi": "DTI*"})
    skip_patterns: List[str] = field(default_factory=lambda: ["*TRACEW*"])
    merge_shells: bool = False
    shell_series_patterns: List[str] = field(default_factory=list)
    b0_series_pattern: Optional[str] = None


@dataclass
class PreprocessConfig:
    """Configuration for preprocessing."""
    cuda: bool = False  # GPU eddy (eddy_cuda); opt-in — most machines lack a CUDA setup
    slice_to_volume: bool = False
    bzero_threshold: int = 10
    resize_voxel: float = 0


@dataclass
class PVSConfig:
    """Configuration for PVS mapping."""
    enabled: bool = True
    threshold: Optional[float] = None  # None = use IQR
    exclude_cerebellum: bool = True


@dataclass
class AnalyzeT1Config:
    """Configuration for T1 analysis."""
    pvs: PVSConfig = field(default_factory=PVSConfig)


@dataclass
class FWEConfig:
    """Configuration for Free Water Elimination."""
    enabled: bool = True
    mask_fallback: str = "median_otsu"  # 'median_otsu' | 'none'
    median_otsu_radius: int = 4
    median_otsu_numpass: int = 2
    median_otsu_dilate: int = 1


@dataclass
class TTIConfig:
    """Configuration for Tissue Tensor Imaging."""
    enabled: bool = False  # opt-in — requires QIT (an optional external tool)
    method: str = "Anisotropic"
    shells: List[int] = field(default_factory=lambda: [0, 1500, 3000])


@dataclass
class ALPSConfig:
    """Configuration for ALPS analysis."""
    enabled: bool = True


@dataclass
class RegionalConfig:
    """Configuration for arterial-territory regional analysis."""
    enabled: bool = False
    atlas_file: Optional[str] = None  # arterial atlas; must be supplied (no default is bundled yet)
    territories: List[str] = field(
        default_factory=lambda: ["ACA", "MCA", "PCA", "WholeBrain"]
    )
    lesion_mask_dir: Optional[str] = None  # optional per-subject lesion masks
    metrics: List[str] = field(
        default_factory=lambda: ["PVS", "FW_F", "FW_AD", "FW_MD"]
    )


@dataclass
class AnalyzeDWIConfig:
    """Configuration for DWI analysis."""
    fwe: FWEConfig = field(default_factory=FWEConfig)
    tti: TTIConfig = field(default_factory=TTIConfig)
    alps: ALPSConfig = field(default_factory=ALPSConfig)
    regional: RegionalConfig = field(default_factory=RegionalConfig)


@dataclass
class ToolPaths:
    """Custom paths for external tools."""
    freesurfer_home: Optional[str] = None
    idio_home: Optional[str] = None


@dataclass
class GlymConfig:
    """Main configuration for glym pipeline."""
    bids_dir: Path
    dicom_dir: Optional[Path] = None

    cores_total: int = 4
    max_parallel_subjects: int = 4

    convert: ConvertConfig = field(default_factory=ConvertConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    analyze_t1: AnalyzeT1Config = field(default_factory=AnalyzeT1Config)
    analyze_dwi: AnalyzeDWIConfig = field(default_factory=AnalyzeDWIConfig)

    exclude_subjects: List[str] = field(default_factory=list)
    tool_paths: ToolPaths = field(default_factory=ToolPaths)

    @property
    def derivatives_dir(self) -> Path:
        """Get the derivatives/glym output directory."""
        return self.bids_dir / "derivatives" / "glym"

    @property
    def logs_dir(self) -> Path:
        """Get the logs directory."""
        return self.derivatives_dir / "logs"

    def subject_dir(self, subject_id: str) -> Path:
        """Get the output directory for a subject."""
        return self.derivatives_dir / subject_id

    def threads_per_subject(self, n_subjects: int) -> int:
        """Calculate threads per subject for parallel processing."""
        n_parallel = min(n_subjects, self.max_parallel_subjects)
        return max(1, self.cores_total // n_parallel)


def load_config(config_path: Path) -> GlymConfig:
    """Load configuration from a JSON file.

    Args:
        config_path: Path to the config JSON file.

    Returns:
        GlymConfig instance.

    Raises:
        ConfigError: If config is invalid.
    """
    config_path = Path(config_path)

    if not config_path.exists():
        raise ConfigError(f"Config file not found: {config_path}")

    try:
        with open(config_path) as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise ConfigError(f"Invalid JSON in config file: {e}")

    return parse_config(data)


def parse_config(data: Dict[str, Any]) -> GlymConfig:
    """Parse configuration dictionary into GlymConfig.

    Args:
        data: Configuration dictionary.

    Returns:
        GlymConfig instance.

    Raises:
        ConfigError: If required fields are missing.
    """
    # Required field
    if "bids_dir" not in data:
        raise ConfigError("Missing required field: bids_dir")

    bids_dir = Path(data["bids_dir"])

    # Optional fields
    dicom_dir = Path(data["dicom_dir"]) if data.get("dicom_dir") else None

    # Parse nested configs
    convert = _parse_convert(data.get("convert", {}))
    preprocess = _parse_preprocess(data.get("preprocess", {}))
    analyze_t1 = _parse_analyze_t1(data.get("analyze_t1", {}))
    analyze_dwi = _parse_analyze_dwi(data.get("analyze_dwi", {}))
    tool_paths = _parse_tool_paths(data.get("tool_paths", {}))

    return GlymConfig(
        bids_dir=bids_dir,
        dicom_dir=dicom_dir,
        cores_total=data.get("cores_total", 4),
        max_parallel_subjects=data.get("max_parallel_subjects", 4),
        convert=convert,
        preprocess=preprocess,
        analyze_t1=analyze_t1,
        analyze_dwi=analyze_dwi,
        exclude_subjects=data.get("exclude_subjects", []),
        tool_paths=tool_paths,
    )


def _parse_convert(data: Dict[str, Any]) -> ConvertConfig:
    """Parse convert configuration."""
    return ConvertConfig(
        patterns=data.get("patterns", {"t1": "T1*", "dwi": "DTI*"}),
        skip_patterns=data.get("skip_patterns", ["*TRACEW*"]),
        merge_shells=data.get("merge_shells", False),
        shell_series_patterns=data.get("shell_series_patterns", []),
        b0_series_pattern=data.get("b0_series_pattern"),
    )


def _parse_preprocess(data: Dict[str, Any]) -> PreprocessConfig:
    """Parse preprocess configuration."""
    return PreprocessConfig(
        cuda=data.get("cuda", False),
        slice_to_volume=data.get("slice_to_volume", False),
        bzero_threshold=data.get("bzero_threshold", 10),
        resize_voxel=data.get("resize_voxel", 0),
    )


def _parse_analyze_t1(data: Dict[str, Any]) -> AnalyzeT1Config:
    """Parse analyze_t1 configuration."""
    pvs_data = data.get("pvs", {})
    pvs = PVSConfig(
        enabled=pvs_data.get("enabled", True),
        threshold=pvs_data.get("threshold"),
        exclude_cerebellum=pvs_data.get("exclude_cerebellum", True),
    )
    return AnalyzeT1Config(pvs=pvs)


def _parse_regional(data: Dict[str, Any]) -> RegionalConfig:
    """Parse regional configuration."""
    return RegionalConfig(
        enabled=data.get("enabled", False),
        atlas_file=data.get("atlas_file"),
        territories=data.get("territories", ["ACA", "MCA", "PCA", "WholeBrain"]),
        lesion_mask_dir=data.get("lesion_mask_dir"),
        metrics=data.get("metrics", ["PVS", "FW_F", "FW_AD", "FW_MD"]),
    )


def _parse_analyze_dwi(data: Dict[str, Any]) -> AnalyzeDWIConfig:
    """Parse analyze_dwi configuration."""
    fwe_data = data.get("fwe", {})
    fwe = FWEConfig(
        enabled=fwe_data.get("enabled", True),
        mask_fallback=fwe_data.get("mask_fallback", "median_otsu"),
        median_otsu_radius=fwe_data.get("median_otsu_radius", 4),
        median_otsu_numpass=fwe_data.get("median_otsu_numpass", 2),
        median_otsu_dilate=fwe_data.get("median_otsu_dilate", 1),
    )

    tti_data = data.get("tti", {})
    tti = TTIConfig(
        enabled=tti_data.get("enabled", False),
        method=tti_data.get("method", "Anisotropic"),
        shells=tti_data.get("shells", [0, 1500, 3000]),
    )

    alps_data = data.get("alps", {})
    alps = ALPSConfig(enabled=alps_data.get("enabled", True))

    regional = _parse_regional(data.get("regional", {}))

    return AnalyzeDWIConfig(fwe=fwe, tti=tti, alps=alps, regional=regional)


def _parse_tool_paths(data: Dict[str, Any]) -> ToolPaths:
    """Parse tool paths configuration."""
    return ToolPaths(
        freesurfer_home=data.get("freesurfer_home"),
        idio_home=data.get("idio_home"),
    )
