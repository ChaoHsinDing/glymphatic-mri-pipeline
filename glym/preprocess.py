"""Preprocessing module - iDIO steps 1-5 + FreeSurfer."""

import os
import shutil
from pathlib import Path
from typing import Optional

from .config import GlymConfig
from .utils.logging import get_logger
from .utils.subprocess import run_command, CommandError
from .utils.parallel import find_bids_subjects, parallel_subjects
from .validate import validate_all_subjects, print_compatibility_matrix, SubjectCapabilities
from .report import PipelineReport, SubjectResult, save_reports


def get_idio_home(config: GlymConfig) -> Path:
    """Get iDIO home directory.

    Args:
        config: glym configuration.

    Returns:
        Path to iDIO installation.

    Raises:
        ValueError: If iDIO not found.
    """
    # Check config first
    if config.tool_paths.idio_home:
        idio_home = Path(config.tool_paths.idio_home)
        if idio_home.exists():
            return idio_home

    # Environment variable + setup download cache (no hardcoded internal paths)
    from .setup_deps import discover_tool_paths
    discovered = discover_tool_paths().get("idio_home")
    if discovered:
        return Path(discovered)

    # Generic fallback locations
    common_paths = [
        Path.home() / "iDIO-master",
        Path("/opt/iDIO"),
    ]
    for p in common_paths:
        if p.exists() and (p / "Main.sh").exists():
            return p

    raise ValueError(
        "iDIO not found. Set iDIO_HOME environment variable or "
        "tool_paths.idio_home in config."
    )


def get_freesurfer_home(config: GlymConfig) -> Path:
    """Get FreeSurfer home directory.

    Args:
        config: glym configuration.

    Returns:
        Path to FreeSurfer installation.

    Raises:
        ValueError: If FreeSurfer not found.
    """
    # Check config first
    if config.tool_paths.freesurfer_home:
        fs_home = Path(config.tool_paths.freesurfer_home)
        if fs_home.exists():
            return fs_home

    # Check environment variable
    env_home = os.environ.get("FREESURFER_HOME")
    if env_home:
        fs_home = Path(env_home)
        if fs_home.exists():
            return fs_home

    raise ValueError(
        "FreeSurfer not found. Set FREESURFER_HOME environment variable or "
        "tool_paths.freesurfer_home in config."
    )


def run_idio_preprocessing(
    subject_bids: Path,
    output_dir: Path,
    config: GlymConfig,
    threads: int
) -> None:
    """Run iDIO preprocessing steps 1-5 for a subject.

    Args:
        subject_bids: Path to subject BIDS directory.
        output_dir: Output directory for preprocessing.
        config: glym configuration.
        threads: Number of threads to use.
    """
    logger = get_logger()

    idio_home = get_idio_home(config)
    preproc_config = config.preprocess

    # Create output directory
    idio_output = output_dir / "idio"
    idio_output.mkdir(parents=True, exist_ok=True)

    # Set up environment. Bound every threading backend to the per-subject
    # budget: mrtrix (dwidenoise/mrdegibbs) and ANTs/ITK otherwise grab all
    # cores each, oversubscribing badly when several subjects run in parallel.
    env = {
        "iDIO_HOME": str(idio_home),
        "OMP_NUM_THREADS": str(threads),
        "MRTRIX_NTHREADS": str(threads),
        "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS": str(threads),
    }

    # Step 1: DWI preparation
    logger.info("  Running iDIO Step 1: DWI preparation")
    cmd = f"bash {idio_home}/1_DWIprep.sh -b {subject_bids} -p {idio_output}"
    run_command(cmd, env=env)

    # Step 2: Bias correction
    logger.info("  Running iDIO Step 2: Bias correction")
    cmd = f"bash {idio_home}/2_BiasCo.sh -p {idio_output}"
    run_command(cmd, env=env)

    # Step 3: Eddy correction
    logger.info("  Running iDIO Step 3: Eddy correction")
    # 3_EddyCo.sh parses -c and -m with getopts "...cm..." (no colon), so they
    # are boolean flags: any "-c 0"/"-m 0" still ENABLES them. Omit to disable.
    cuda_flag = "-c" if preproc_config.cuda else ""
    stv_flag = "-m" if preproc_config.slice_to_volume else ""
    resize_flag = f"-r {preproc_config.resize_voxel}" if preproc_config.resize_voxel > 0 else ""
    bzero_flag = f"-t {preproc_config.bzero_threshold}"

    cmd = f"bash {idio_home}/3_EddyCo.sh -p {idio_output} {cuda_flag} {stv_flag} {resize_flag} {bzero_flag}"
    run_command(cmd, env=env)

    # Step 4: T1 preprocessing
    logger.info("  Running iDIO Step 4: T1 preprocessing")
    cmd = f"bash {idio_home}/4_T1preproc.sh -p {idio_output} -a {idio_home}/share"
    run_command(cmd, env=env)

    # Step 5: DTI fitting
    logger.info("  Running iDIO Step 5: DTI fitting")
    cmd = f"bash {idio_home}/5_DTIFIT.sh -p {idio_output} {bzero_flag}"
    run_command(cmd, env=env)

    # Copy key outputs to preprocess directory
    preprocess_out = output_dir / "preprocess"
    preprocess_out.mkdir(parents=True, exist_ok=True)

    # Link or copy preprocessed data
    preprocessed_data = idio_output / "Preprocessed_data"
    if preprocessed_data.exists():
        for f in preprocessed_data.iterdir():
            dest = preprocess_out / f.name
            if not dest.exists():
                if f.is_file():
                    shutil.copy2(f, dest)

    copy_dti_outputs(idio_output / "5_DTIFIT", preprocess_out)


def copy_dti_outputs(dti_dir: Path, preprocess_out: Path) -> None:
    """Copy the DTI maps that later stages use (the tensor is for ALPS).

    Args:
        dti_dir: iDIO 5_DTIFIT directory.
        preprocess_out: Destination; existing files are kept.
    """
    for name in ("FA", "MD", "tensor"):
        dest = preprocess_out / f"{name}.nii.gz"
        for f in dti_dir.glob(f"*_{name}.nii.gz"):
            if not dest.exists():
                shutil.copy2(f, dest)


def run_freesurfer_recon(
    t1_file: Path,
    output_dir: Path,
    subject_id: str,
    config: GlymConfig,
    threads: int
) -> Path:
    """Run FreeSurfer recon-all for a subject.

    Args:
        t1_file: Path to T1w NIfTI file.
        output_dir: Output directory.
        subject_id: Subject identifier.
        config: glym configuration.
        threads: Number of threads to use.

    Returns:
        Path to FreeSurfer subject directory.
    """
    logger = get_logger()

    fs_home = get_freesurfer_home(config)
    fs_output = output_dir / "freesurfer"
    fs_output.mkdir(parents=True, exist_ok=True)

    # Set up FreeSurfer environment
    env = {
        "FREESURFER_HOME": str(fs_home),
        "SUBJECTS_DIR": str(fs_output),
    }

    # Source FreeSurfer setup (add to PATH)
    fs_bin = fs_home / "bin"
    current_path = os.environ.get("PATH", "")
    env["PATH"] = f"{fs_bin}:{current_path}"

    # Run recon-all
    logger.info("  Running FreeSurfer recon-all (this may take several hours)")
    cmd = (
        f"recon-all -i {t1_file} -s recon -all "
        f"-threads {threads}"
    )

    run_command(cmd, env=env, cwd=fs_output)

    return fs_output / "recon"


def preprocess_subject(subject_path: Path, threads: int, config: GlymConfig) -> dict:
    """Preprocess a single subject.

    Args:
        subject_path: Path to subject BIDS directory.
        threads: Number of threads to use.
        config: glym configuration.

    Returns:
        Dict with processing results.
    """
    logger = get_logger()
    subject_id = subject_path.name

    logger.info(f"Preprocessing {subject_id}")

    # Create output directory
    output_dir = config.subject_dir(subject_id)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Resume logic: skip if already completed
    fs_done = output_dir / "freesurfer" / "recon" / "scripts" / "recon-all.done"
    idio_done = output_dir / "idio" / "5_DTIFIT"
    if fs_done.exists() and idio_done.exists():
        logger.info(f"  {subject_id} already completed, skipping")
        return {
            "subject_id": subject_id,
            "freesurfer_dir": str(output_dir / "freesurfer" / "recon"),
            "has_dwi": True,
        }
    # Find T1 file
    t1_files = list((subject_path / "anat").glob("*T1w.nii.gz"))
    if not t1_files:
        t1_files = list((subject_path / "anat").glob("*T1w.nii"))
    if not t1_files:
        raise FileNotFoundError(f"No T1w file found for {subject_id}")
    t1_file = t1_files[0]

    # Check for DWI
    dwi_files = list((subject_path / "dwi").glob("*dwi.nii.gz"))
    if not dwi_files:
        dwi_files = list((subject_path / "dwi").glob("*dwi.nii"))
    has_dwi = len(dwi_files) > 0

    # Run iDIO preprocessing (DWI + T1 registration)
    if has_dwi:
        run_idio_preprocessing(subject_path, output_dir, config, threads)
    else:
        logger.warning(f"  No DWI data for {subject_id}, skipping iDIO")

    # Run FreeSurfer recon-all (for PVS mapping)
    fs_dir = run_freesurfer_recon(t1_file, output_dir, subject_id, config, threads)

    logger.info(f"  Preprocessing complete for {subject_id}")

    return {
        "subject_id": subject_id,
        "freesurfer_dir": str(fs_dir),
        "has_dwi": has_dwi,
    }


def run_preprocess(config: GlymConfig) -> PipelineReport:
    """Run preprocessing for all subjects.

    Args:
        config: glym configuration.

    Returns:
        PipelineReport with results.
    """
    logger = get_logger()

    report = PipelineReport(config_file=str(config.bids_dir))

    logger.info("Starting preprocessing")
    logger.info(f"BIDS directory: {config.bids_dir}")
    logger.info(f"Output directory: {config.derivatives_dir}")

    # Upfront validation
    logger.info("\nValidating subjects...")
    capabilities = validate_all_subjects(config.bids_dir, config.exclude_subjects)
    print_compatibility_matrix(capabilities)

    if not capabilities:
        logger.warning("No subjects found in BIDS directory")
        return report

    # Create capabilities lookup
    caps_lookup = {c.subject_id: c for c in capabilities}

    logger.info(f"Found {len(capabilities)} subjects to preprocess")
    logger.info("Proceeding with adjusted analyses...\n")

    # Find subjects
    subjects = find_bids_subjects(config.bids_dir, config.exclude_subjects)

    # Create wrapper function that includes config and validation
    # def process_func(subject_path: Path, threads: int) -> dict:
       # return preprocess_subject(subject_path, threads, config)

    # Process subjects
    import functools
    process_func = functools.partial(preprocess_subject, config=config)

    results = parallel_subjects(
        subjects=subjects,
        process_func=process_func,
        cores_total=config.cores_total,
        max_parallel=config.max_parallel_subjects,
        stop_on_error=False,
    )

    # Build report
    for subject_id, result in results.items():
        caps = caps_lookup.get(subject_id)

        if isinstance(result, dict) and "error" in result:
            subj_result = SubjectResult(
                subject_id=subject_id,
                status="failed",
                capabilities=caps,
                errors=[result["error"]],
            )
        else:
            subj_result = SubjectResult(
                subject_id=subject_id,
                status="completed",
                capabilities=caps,
                warnings=caps.warnings if caps else [],
            )

        report.add_result(subj_result)

    # Summary
    logger.info(f"\nPreprocessing complete. {len(results)} subjects processed.")

    return report
