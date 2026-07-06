"""T1-based analysis module - PVS mapping."""

from pathlib import Path
from typing import Optional

from .config import GlymConfig
from .utils.logging import get_logger
from .utils.subprocess import run_command
from .utils.parallel import find_bids_subjects, parallel_subjects
from .pvs.denoise import anlm_denoise
from .pvs.segment import create_wm_mask_for_pvs
from .pvs.threshold import apply_threshold


def run_frangi_filter(
    input_file: Path,
    output_file: Path,
    threads: int = 1,
    scale_low: float = 0.1,
    scale_high: float = 5.0
) -> None:
    """Run QIT Frangi filter to enhance tubular structures.

    Args:
        input_file: Path to input (denoised T1w).
        output_file: Path for Frangi-filtered output.
        threads: Number of threads.
        scale_low: Minimum scale for Frangi filter.
        scale_high: Maximum scale for Frangi filter.
    """
    logger = get_logger()

    logger.info("  Running Frangi filter (QIT)")

    cmd = (
        f"qit VolumeFilterFrangi "
        f"--input {input_file} "
        f"--low {scale_low} "
        f"--high {scale_high} "
        f"--threads {threads} "
        f"--dark "  # PVS appear dark on T1w
        f"--output {output_file}"
    )

    run_command(cmd)

    logger.info(f"    Saved: {output_file.name}")


def run_pvs_mapping(
    subject_dir: Path,
    config: GlymConfig,
    threads: int
) -> dict:
    """Run PVS mapping for a single subject.

    Workflow:
    1. Get T1w from FreeSurfer (brain.mgz)
    2. ANLM denoise (Python/DIPY)
    3. Frangi filter (QIT)
    4. Create WM mask (5ttgen hsvs, exclude cerebellum)
    5. Apply mask and threshold

    Args:
        subject_dir: Path to subject's glym derivatives directory.
        config: glym configuration.
        threads: Number of threads.

    Returns:
        Dict with PVS mapping results.
    """
    logger = get_logger()

    subject_id = subject_dir.name
    pvs_config = config.analyze_t1.pvs

    # Output directory
    pvs_dir = subject_dir / "pvs"
    pvs_dir.mkdir(parents=True, exist_ok=True)

    staged_dir = pvs_dir / "Staged_Outputs"
    staged_dir.mkdir(parents=True, exist_ok=True)

    # Find FreeSurfer directory
    fs_dir = subject_dir / "freesurfer" / "recon"
    if not fs_dir.exists():
        raise FileNotFoundError(f"FreeSurfer directory not found: {fs_dir}")

    # Step 1: Get T1w from FreeSurfer
    brain_mgz = fs_dir / "mri" / "brain.mgz"
    if not brain_mgz.exists():
        raise FileNotFoundError(f"brain.mgz not found: {brain_mgz}")

    t1_nii = staged_dir / "T1w.nii.gz"
    logger.info("  Converting brain.mgz to NIfTI")
    run_command(f"mrconvert {brain_mgz} {t1_nii} -force")

    # Step 2: ANLM denoise
    t1_denoised = staged_dir / "T1w_denoised.nii.gz"
    anlm_denoise(t1_nii, t1_denoised)

    # Step 3: Frangi filter
    frangi_output = staged_dir / "FrangiTube.nii.gz"
    run_frangi_filter(t1_denoised, frangi_output, threads)

    # Step 4: Create WM mask (with cerebellum exclusion)
    wm_mask = create_wm_mask_for_pvs(
        freesurfer_dir=fs_dir,
        output_dir=staged_dir,
        exclude_cerebellum_flag=pvs_config.exclude_cerebellum,
        threads=threads
    )

    # Step 5: Apply WM mask to Frangi output
    frangi_masked = staged_dir / "FrangiTube_masked.nii.gz"
    run_command(f"fslmaths {frangi_output} -mul {wm_mask} {frangi_masked}")

    # Step 6: Threshold to create final PVS map
    pvs_output = pvs_dir / "PVS_Mapping.nii.gz"
    threshold_used = apply_threshold(
        input_file=frangi_masked,
        output_file=pvs_output,
        threshold=pvs_config.threshold,
        mask_file=wm_mask
    )

    logger.info(f"  PVS mapping complete for {subject_id}")

    return {
        "subject_id": subject_id,
        "pvs_map": str(pvs_output),
        "threshold": threshold_used,
    }


def analyze_subject(subject_path: Path, threads: int, config: GlymConfig) -> dict:
    """Run T1 analysis for a single subject.

    Args:
        subject_path: Path to subject BIDS directory.
        threads: Number of threads.
        config: glym configuration.

    Returns:
        Dict with analysis results.
    """
    logger = get_logger()

    subject_id = subject_path.name
    subject_dir = config.subject_dir(subject_id)

    logger.info(f"Analyzing T1 for {subject_id}")

    results = {"subject_id": subject_id}

    # Run PVS mapping if enabled
    if config.analyze_t1.pvs.enabled:
        pvs_results = run_pvs_mapping(subject_dir, config, threads)
        results["pvs"] = pvs_results

    return results


def run_analyze_t1(config: GlymConfig) -> None:
    """Run T1-based analyses for all subjects.

    Args:
        config: glym configuration.
    """
    logger = get_logger()

    logger.info("Starting T1 analysis")
    logger.info(f"BIDS directory: {config.bids_dir}")

    # Check what's enabled
    if not config.analyze_t1.pvs.enabled:
        logger.info("No T1 analyses enabled, skipping")
        return

    # Find subjects
    subjects = find_bids_subjects(config.bids_dir, config.exclude_subjects)

    if not subjects:
        logger.warning("No subjects found")
        return

    logger.info(f"Found {len(subjects)} subjects for T1 analysis")

    # Create wrapper function
    def process_func(subject_path: Path, threads: int) -> dict:
        return analyze_subject(subject_path, threads, config)

    # Process subjects
    results = parallel_subjects(
        subjects=subjects,
        process_func=process_func,
        cores_total=config.cores_total,
        max_parallel=config.max_parallel_subjects,
        stop_on_error=True,
    )

    logger.info(f"\nT1 analysis complete. {len(results)} subjects processed.")
