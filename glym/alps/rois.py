"""Region-of-interest definition for the ALPS index.

The four ROIs are pieces of white-matter tracts of the JHU ICBM-DTI-81 label
atlas, cut to an axial slab at the level of the lateral ventricles. They are
built at run time from the copy of the atlas that ships with the user's own FSL
installation, so no atlas or mask file is redistributed with glym.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import nibabel as nib
import numpy as np


@dataclass(frozen=True)
class AlpsRoi:
    """One ALPS region of interest."""
    name: str
    tracts: str
    jhu_labels: Tuple[int, ...]  # values in JHU-ICBM-labels-2mm.nii.gz
    expected_voxels: int         # in the 2 mm atlas, inside the slab


LEFT_PROJECTION = AlpsRoi(
    "left_projection", "superior + posterior corona radiata, left", (26, 28), 675)
LEFT_ASSOCIATION = AlpsRoi(
    "left_association", "superior longitudinal fasciculus, left", (42,), 451)
RIGHT_PROJECTION = AlpsRoi(
    "right_projection", "superior + posterior corona radiata, right", (25, 27), 662)
RIGHT_ASSOCIATION = AlpsRoi(
    "right_association", "superior longitudinal fasciculus, right", (41,), 448)

ALPS_ROIS = (LEFT_PROJECTION, LEFT_ASSOCIATION, RIGHT_PROJECTION, RIGHT_ASSOCIATION)

#: Axial slab, as inclusive array indices k of the 2 mm grid (z = 2k - 72 mm),
#: that is slice centres at MNI z = 24 to 32 mm.
SLAB_FIRST_SLICE = 48
SLAB_LAST_SLICE = 52

#: Grid of the FSL JHU 2 mm images. Array index i increases from right to left.
ATLAS_SHAPE = (91, 109, 91)
ATLAS_AFFINE = np.array([
    [-2.0, 0.0, 0.0, 90.0],
    [0.0, 2.0, 0.0, -126.0],
    [0.0, 0.0, 2.0, -72.0],
    [0.0, 0.0, 0.0, 1.0],
])


def find_jhu_atlas(fsl_dir: Optional[Path] = None) -> Tuple[Path, Path]:
    """Locate the JHU label image and FA template of the FSL installation.

    Args:
        fsl_dir: FSL directory. If None, the FSLDIR environment variable is used.

    Returns:
        Tuple of (label image, FA template).

    Raises:
        FileNotFoundError: If FSLDIR is not set or a file is missing.
    """
    if fsl_dir is None:
        env_dir = os.environ.get("FSLDIR")
        if not env_dir:
            raise FileNotFoundError(
                "FSLDIR is not set; ALPS needs the JHU atlas that ships with FSL"
            )
        fsl_dir = Path(env_dir)

    atlas_dir = Path(fsl_dir) / "data" / "atlases" / "JHU"
    labels = atlas_dir / "JHU-ICBM-labels-2mm.nii.gz"
    template = atlas_dir / "JHU-ICBM-FA-2mm.nii.gz"
    for path in (labels, template):
        if not path.exists():
            raise FileNotFoundError(f"FSL atlas file not found: {path}")
    return labels, template


def check_atlas_grid(img, description: str) -> None:
    """Raise ValueError unless *img* starts on the JHU 2 mm grid."""
    if img.shape[:3] != ATLAS_SHAPE or not np.allclose(img.affine, ATLAS_AFFINE, atol=1e-3):
        raise ValueError(
            f"{description} is not on the JHU 2 mm grid "
            f"(shape {img.shape}, affine {img.affine.tolist()})"
        )


def build_roi_masks(labels_file: Path) -> Dict[str, np.ndarray]:
    """Build the four ROI masks from the JHU label image.

    Args:
        labels_file: FSL's JHU-ICBM-labels-2mm.nii.gz.

    Returns:
        Dict mapping ROI name to a boolean mask on the atlas grid.

    Raises:
        ValueError: If the grid or a voxel count differs from the definition,
            which means that this atlas version would give other ROIs.
    """
    img = nib.load(str(labels_file))
    check_atlas_grid(img, "JHU label image")
    labels = np.asarray(img.dataobj)
    if labels.shape != ATLAS_SHAPE:
        raise ValueError(f"JHU label image is not 3D (shape {labels.shape})")

    slab = np.zeros(ATLAS_SHAPE, dtype=bool)
    slab[:, :, SLAB_FIRST_SLICE:SLAB_LAST_SLICE + 1] = True

    masks = {}
    for roi in ALPS_ROIS:
        mask = np.isin(labels, roi.jhu_labels) & slab
        voxels = int(mask.sum())
        if voxels != roi.expected_voxels:
            raise ValueError(
                f"ROI {roi.name} has {voxels} voxels, expected {roi.expected_voxels}; "
                "the JHU atlas of this FSL version differs from the one ALPS was defined on"
            )
        masks[roi.name] = mask
    return masks


def save_roi_masks(masks: Dict[str, np.ndarray], output_dir: Path) -> Dict[str, Path]:
    """Write the ROI masks as ``roi_<name>.nii.gz`` for inspection."""
    paths = {}
    for name, mask in masks.items():
        path = Path(output_dir) / f"roi_{name}.nii.gz"
        nib.save(nib.Nifti1Image(mask.astype(np.uint8), ATLAS_AFFINE), str(path))
        paths[name] = path
    return paths
