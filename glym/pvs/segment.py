"""White matter segmentation for PVS mapping."""

import numpy as np
import nibabel as nib
from pathlib import Path

from ..utils.logging import get_logger
from ..utils.subprocess import run_command


# FreeSurfer aseg labels for cerebellum
CEREBELLUM_LABELS = [
    7,   # Left-Cerebellum-White-Matter
    8,   # Left-Cerebellum-Cortex
    46,  # Right-Cerebellum-White-Matter
    47,  # Right-Cerebellum-Cortex
]

# FreeSurfer aseg labels for ventricles (to exclude)
VENTRICLE_LABELS = [
    4,   # Left-Lateral-Ventricle
    5,   # Left-Inf-Lat-Vent
    14,  # 3rd-Ventricle
    15,  # 4th-Ventricle
    24,  # CSF
    43,  # Right-Lateral-Ventricle
    44,  # Right-Inf-Lat-Vent
]


def run_5ttgen_hsvs(
    freesurfer_dir: Path,
    output_file: Path,
    threads: int = 1
) -> None:
    """Run MRtrix3 5ttgen hsvs to create 5-tissue-type image.

    Args:
        freesurfer_dir: Path to FreeSurfer recon-all output directory.
        output_file: Output path for 5tt image.
        threads: Number of threads.
    """
    logger = get_logger()

    logger.info("  Running 5ttgen hsvs")

    scratch_dir = output_file.parent / "5tt_scratch"
    scratch_dir.mkdir(parents=True, exist_ok=True)

    cmd = (
        f"5ttgen hsvs -nocrop {freesurfer_dir} {output_file} "
        f"-nocleanup -nthreads {threads} -scratch {scratch_dir} -force"
    )

    run_command(cmd)

    logger.info(f"    Saved: {output_file.name}")


def extract_wm_mask(
    fivett_file: Path,
    output_file: Path
) -> None:
    """Extract white matter mask from 5tt image.

    The 5tt image has 5 volumes:
    0: Cortical GM
    1: Subcortical GM
    2: White Matter
    3: CSF
    4: Pathological tissue

    Args:
        fivett_file: Path to 5tt NIfTI file.
        output_file: Output path for WM mask.
    """
    logger = get_logger()

    logger.info("  Extracting white matter mask from 5tt")

    # Use fslroi to extract WM (volume index 2)
    cmd = f"fslroi {fivett_file} {output_file} 2 1"
    run_command(cmd)

    # Binarize
    cmd = f"fslmaths {output_file} -thr 0.5 -bin {output_file}"
    run_command(cmd)

    logger.info(f"    Saved: {output_file.name}")


def exclude_cerebellum(
    wm_mask_file: Path,
    aseg_file: Path,
    output_file: Path
) -> None:
    """Remove cerebellum from white matter mask.

    Args:
        wm_mask_file: Path to WM mask.
        aseg_file: Path to FreeSurfer aseg.mgz (will be converted).
        output_file: Output path for WM mask without cerebellum.
    """
    logger = get_logger()

    logger.info("  Excluding cerebellum from WM mask")

    work_dir = output_file.parent
    aseg_nii = work_dir / "aseg.nii.gz"

    # Convert aseg.mgz to NIfTI if needed
    if aseg_file.suffix == ".mgz":
        cmd = f"mrconvert {aseg_file} {aseg_nii} -force"
        run_command(cmd)
    else:
        aseg_nii = aseg_file

    # Load images
    wm_img = nib.load(wm_mask_file)
    wm_data = wm_img.get_fdata()

    aseg_img = nib.load(aseg_nii)
    aseg_data = aseg_img.get_fdata()

    # Create cerebellum mask
    cerebellum_mask = np.zeros_like(aseg_data, dtype=bool)
    for label in CEREBELLUM_LABELS:
        cerebellum_mask |= (aseg_data == label)

    # Remove cerebellum from WM mask
    wm_no_cereb = wm_data.copy()
    wm_no_cereb[cerebellum_mask] = 0

    # Save output
    output_img = nib.Nifti1Image(wm_no_cereb.astype(np.float32), wm_img.affine, wm_img.header)
    nib.save(output_img, output_file)

    n_removed = int(np.sum(cerebellum_mask & (wm_data > 0)))
    logger.info(f"    Removed {n_removed} cerebellum voxels from WM mask")
    logger.info(f"    Saved: {output_file.name}")


def create_wm_mask_for_pvs(
    freesurfer_dir: Path,
    output_dir: Path,
    exclude_cerebellum_flag: bool = True,
    threads: int = 1
) -> Path:
    """Create white matter mask for PVS mapping.

    Args:
        freesurfer_dir: Path to FreeSurfer recon-all output.
        output_dir: Output directory for intermediate files.
        exclude_cerebellum_flag: Whether to exclude cerebellum.
        threads: Number of threads.

    Returns:
        Path to final WM mask.
    """
    logger = get_logger()

    output_dir.mkdir(parents=True, exist_ok=True)

    # Run 5ttgen hsvs
    fivett_file = output_dir / "5tt.nii.gz"
    run_5ttgen_hsvs(freesurfer_dir, fivett_file, threads)

    # Extract WM mask
    wm_mask_file = output_dir / "WM_mask.nii.gz"
    extract_wm_mask(fivett_file, wm_mask_file)

    # Exclude cerebellum if requested
    if exclude_cerebellum_flag:
        aseg_file = freesurfer_dir / "mri" / "aseg.mgz"
        wm_final = output_dir / "WM_mask_no_cerebellum.nii.gz"
        exclude_cerebellum(wm_mask_file, aseg_file, wm_final)
        return wm_final

    return wm_mask_file
