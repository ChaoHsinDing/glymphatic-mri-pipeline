"""ANLM denoising for PVS mapping (replaces MATLAB)."""

import numpy as np
import nibabel as nib
from pathlib import Path

from ..utils.logging import get_logger


def anlm_denoise(input_file: Path, output_file: Path, patch_radius: int = 1, block_radius: int = 5) -> None:
    """Apply ANLM (Adaptive Non-Local Means) denoising to T1w image.

    Uses DIPY's non-local means implementation.

    Args:
        input_file: Path to input NIfTI file.
        output_file: Path for output denoised NIfTI file.
        patch_radius: Patch radius for NLM (default: 1).
        block_radius: Block radius for NLM (default: 5).
    """
    logger = get_logger()

    logger.info(f"  ANLM denoising: {input_file.name}")

    # Load image
    img = nib.load(input_file)
    data = img.get_fdata().astype(np.float64)

    # Import DIPY denoising
    from dipy.denoise.nlmeans import nlmeans
    from dipy.denoise.noise_estimate import estimate_sigma

    # Estimate noise sigma
    sigma = estimate_sigma(data)
    # dipy's estimate_sigma can return a scalar OR an ndarray (per-channel),
    # so format defensively to keep logging from crashing the pipeline.
    sigma_for_log = float(np.mean(sigma)) if hasattr(sigma, "shape") and getattr(sigma, "ndim", 0) > 0 else float(sigma)
    logger.info(f"    Estimated noise sigma: {sigma_for_log:.4f}")

    # Apply non-local means denoising
    denoised = nlmeans(
        data,
        sigma=sigma,
        patch_radius=patch_radius,
        block_radius=block_radius,
        rician=True  # T1w images typically have Rician noise
    )

    # Save output
    output_img = nib.Nifti1Image(denoised.astype(np.float32), img.affine, img.header)
    nib.save(output_img, output_file)

    logger.info(f"    Saved: {output_file.name}")
