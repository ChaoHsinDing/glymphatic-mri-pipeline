"""Thresholding functions for PVS mapping (replaces MATLAB)."""

import numpy as np
import nibabel as nib
from pathlib import Path
from typing import Optional

from ..utils.logging import get_logger


def compute_iqr_threshold(data: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """Compute IQR-based threshold for PVS detection.

    Args:
        data: Image data array.
        mask: Optional binary mask to restrict computation.

    Returns:
        Threshold value (Q3 + 1.5 * IQR).
    """
    if mask is not None:
        values = data[mask > 0]
    else:
        values = data[data > 0]  # Exclude zeros

    q1 = np.percentile(values, 25)
    q3 = np.percentile(values, 75)
    iqr = q3 - q1

    threshold = q3 + 1.5 * iqr
    return threshold


def apply_threshold(
    input_file: Path,
    output_file: Path,
    threshold: Optional[float] = None,
    mask_file: Optional[Path] = None
) -> float:
    """Apply threshold to create binary PVS map.

    Args:
        input_file: Path to Frangi-filtered image.
        output_file: Path for output PVS map.
        threshold: Threshold value. If None, compute IQR-based threshold.
        mask_file: Optional mask file to restrict thresholding.

    Returns:
        The threshold value used.
    """
    logger = get_logger()

    # Load input
    img = nib.load(input_file)
    data = img.get_fdata()

    # Load mask if provided
    mask = None
    if mask_file and mask_file.exists():
        mask_img = nib.load(mask_file)
        mask = mask_img.get_fdata()

    # Compute threshold if not provided
    if threshold is None:
        threshold = compute_iqr_threshold(data, mask)
        logger.info(f"    Computed IQR threshold: {threshold:.6f}")
    else:
        logger.info(f"    Using provided threshold: {threshold:.6f}")

    # Apply threshold
    pvs_map = (data > threshold).astype(np.float32)

    # Apply mask if provided
    if mask is not None:
        pvs_map = pvs_map * (mask > 0).astype(np.float32)

    # Save output
    output_img = nib.Nifti1Image(pvs_map, img.affine, img.header)
    nib.save(output_img, output_file)

    # Count PVS voxels
    n_pvs = int(np.sum(pvs_map > 0))
    logger.info(f"    PVS voxels detected: {n_pvs}")
    logger.info(f"    Saved: {output_file.name}")

    return threshold
