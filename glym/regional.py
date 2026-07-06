"""Arterial-territory regional analysis (ACA/MCA/PCA + whole brain).

Warps an arterial atlas into subject space, builds per-territory binary masks,
and aggregates per-metric (PVS / FW_F / FW_AD / FW_MD) mean + volume per territory,
with optional lesion-mask exclusion. Cohort assumptions are removed: territories,
atlas, metrics and lesion directory are all config-driven.

Out of scope (roadmap): QIT ``bitensor_frac`` TTI-derived regional readout.
"""

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import nibabel as nib

from .utils.logging import get_logger
from .utils.subprocess import run_command


#: Johns Hopkins ArterialAtlas Level-1 label ranges (inclusive) per territory.
#: These are published atlas properties, not cohort attributes.
ARTERIAL_ATLAS_L1_RANGES: Dict[str, Tuple[int, int]] = {
    "ACA": (1, 4),
    "MCA": (5, 16),
    "PCA": (17, 24),
}

#: Where each supported metric map lives under the subject derivatives dir.
METRIC_FILES: Dict[str, Tuple[str, str]] = {
    "PVS": ("pvs", "PVS_Mapping.nii.gz"),
    "FW_F": ("fwe", "FW_F.nii.gz"),
    "FW_AD": ("fwe", "FW_AD.nii.gz"),
    "FW_MD": ("fwe", "FW_MD.nii.gz"),
}


@dataclass
class RegionalResult:
    """Per-subject regional analysis outcome."""
    subject: str
    territory_stats: dict = field(default_factory=dict)  # {metric: {territory: {'mean','volume'}}}
    masks: dict = field(default_factory=dict)            # {territory: path (str)}
    stats_files: list = field(default_factory=list)      # persisted JSON/CSV stat tables (str paths)


def write_territory_stats(territory_stats: dict, out_dir: Path) -> List[str]:
    """Persist per-territory stats to ``regional_stats.{json,csv}`` under *out_dir*.

    Returns the written file paths (str). The CSV has columns
    ``metric,territory,mean,volume`` so the numeric readout is analysis-ready.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "regional_stats.json"
    csv_path = out_dir / "regional_stats.csv"

    json_path.write_text(json.dumps(territory_stats, indent=2) + "\n")

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "territory", "mean", "volume"])
        for metric, per_territory in territory_stats.items():
            for territory, vals in per_territory.items():
                writer.writerow([metric, territory, vals["mean"], vals["volume"]])

    return [str(json_path), str(csv_path)]


def warp_atlas_to_subject(atlas_file: Path, t1: Path, fs_dir: Path, out_dir: Path) -> Path:
    """Warp a template-space arterial atlas into subject T1 space.

    Uses FreeSurfer ``mri_vol2vol`` with the recon's ``talairach.xfm`` (inverted,
    nearest-neighbour to preserve integer labels), resampling onto the *t1* grid.
    Returns the written ``atlas_in_subject.nii.gz`` path.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "atlas_in_subject.nii.gz"
    xfm = Path(fs_dir) / "mri" / "transforms" / "talairach.xfm"

    cmd = (
        f"mri_vol2vol --mov {atlas_file} --targ {t1} "
        f"--xfm {xfm} --inv --interp nearest --o {out_path}"
    )
    run_command(cmd)
    return out_path


def build_territory_masks(
    atlas_in_subject: Path, territories: List[str], out_dir: Path
) -> Dict[str, Path]:
    """Split a subject-space arterial atlas into per-territory binary masks.

    ``ACA``/``MCA``/``PCA`` use the ArterialAtlas Level-1 label ranges;
    ``WholeBrain`` is all non-zero labels. Writes ``{territory}_mask.nii.gz`` under
    *out_dir* and returns ``{territory: Path}``. Raises ValueError for any
    unsupported territory name.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    atlas_img = nib.load(str(atlas_in_subject))
    atlas_data = np.rint(atlas_img.get_fdata()).astype(int)

    masks: Dict[str, Path] = {}
    for territory in territories:
        if territory == "WholeBrain":
            mask = (atlas_data > 0).astype(np.uint8)
        elif territory in ARTERIAL_ATLAS_L1_RANGES:
            lo, hi = ARTERIAL_ATLAS_L1_RANGES[territory]
            mask = ((atlas_data >= lo) & (atlas_data <= hi)).astype(np.uint8)
        else:
            raise ValueError(
                f"Unknown territory '{territory}'; expected one of "
                f"{sorted(ARTERIAL_ATLAS_L1_RANGES)} or 'WholeBrain'"
            )
        out_path = out_dir / f"{territory}_mask.nii.gz"
        nib.save(nib.Nifti1Image(mask, atlas_img.affine), str(out_path))
        masks[territory] = out_path
    return masks


def aggregate_territory_stats(
    metric_map: Path,
    territory_masks: Dict[str, Path],
    lesion_mask: Optional[Path] = None,
) -> dict:
    """Compute mean + voxel volume of a metric map within each territory mask.

    When *lesion_mask* is provided and exists, its voxels are excluded from every
    territory before aggregation. Returns ``{territory: {'mean': float, 'volume': int}}``;
    ``mean`` is ``nan`` when a territory selects no voxels.
    """
    metric_data = nib.load(str(metric_map)).get_fdata()

    lesion_bool = None
    if lesion_mask is not None and Path(lesion_mask).exists():
        lesion_bool = nib.load(str(lesion_mask)).get_fdata() > 0
        if lesion_bool.shape != metric_data.shape:
            raise ValueError(
                f"Lesion shape {lesion_bool.shape} does not match metric grid "
                f"{metric_data.shape} for {lesion_mask}"
            )

    stats: dict = {}
    for territory, mask_path in territory_masks.items():
        terr_bool = nib.load(str(mask_path)).get_fdata() > 0
        if lesion_bool is not None:
            terr_bool = terr_bool & ~lesion_bool
        volume = int(terr_bool.sum())
        mean = float(metric_data[terr_bool].mean()) if volume > 0 else float("nan")
        stats[territory] = {"mean": mean, "volume": volume}
    return stats


def _resolve_metric_paths(subject_dir: Path, metrics: List[str]) -> Dict[str, Optional[Path]]:
    """Map requested metric names to their expected files under *subject_dir*."""
    paths: Dict[str, Optional[Path]] = {}
    for m in metrics:
        if m in METRIC_FILES:
            sub, fname = METRIC_FILES[m]
            paths[m] = subject_dir / sub / fname
        else:
            paths[m] = None
    return paths


def run_regional(subject: str, config, deriv_dir: Path) -> RegionalResult:
    """Run regional territory analysis for one subject.

    Warps the configured arterial atlas into subject space, builds territory masks,
    and aggregates each configured metric per territory (with optional per-subject
    lesion exclusion). Returns a :class:`RegionalResult`.
    """
    logger = get_logger()
    regional = config.analyze_dwi.regional
    deriv_dir = Path(deriv_dir)
    subject_dir = deriv_dir / subject
    out_dir = subject_dir / "regional"
    out_dir.mkdir(parents=True, exist_ok=True)

    if regional.atlas_file:
        atlas_file = Path(regional.atlas_file)
    else:
        raise ValueError(
            "regional.atlas_file is not set. Provide an arterial atlas path in "
            "config (analyze_dwi.regional.atlas_file); no default atlas is bundled "
            "or auto-downloaded yet."
        )

    t1 = subject_dir / "freesurfer" / "recon" / "mri" / "brain.mgz"
    fs_dir = subject_dir / "freesurfer" / "recon"
    xfm = fs_dir / "mri" / "transforms" / "talairach.xfm"
    if not t1.exists() or not xfm.exists():
        raise FileNotFoundError(
            f"FreeSurfer recon not found for {subject} (expected {t1} and {xfm}); "
            "run 'glym preprocess' before regional analysis."
        )

    atlas_in_subject = warp_atlas_to_subject(atlas_file, t1, fs_dir, out_dir)
    territory_masks = build_territory_masks(atlas_in_subject, regional.territories, out_dir)

    lesion_mask: Optional[Path] = None
    if regional.lesion_mask_dir:
        candidate = Path(regional.lesion_mask_dir) / f"{subject}.nii.gz"
        if candidate.exists():
            lesion_mask = candidate

    metric_paths = _resolve_metric_paths(subject_dir, regional.metrics)
    territory_stats: dict = {}
    for metric, metric_map in metric_paths.items():
        if metric_map is None or not metric_map.exists():
            logger.warning(f"  Regional: metric map for {metric} not found, skipping")
            continue
        territory_stats[metric] = aggregate_territory_stats(
            metric_map, territory_masks, lesion_mask
        )

    stats_files = write_territory_stats(territory_stats, out_dir)

    return RegionalResult(
        subject=subject,
        territory_stats=territory_stats,
        masks={k: str(v) for k, v in territory_masks.items()},
        stats_files=stats_files,
    )
