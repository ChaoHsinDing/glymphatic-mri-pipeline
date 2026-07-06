"""DWI-based analysis module - FWE, TTI, ALPS."""

import os
from pathlib import Path
from typing import Optional, List

import numpy as np
import nibabel as nib

from .config import GlymConfig
from .utils.logging import get_logger
from .utils.subprocess import run_command
from .utils.parallel import find_bids_subjects, parallel_subjects
from .validate import validate_subject, SubjectCapabilities, SubjectResult, AnalysisResult
from .report import PipelineReport


def _median_otsu_mask(data, radius: int, numpass: int, dilate: int):
    """Self-generate a DWI brain mask with DIPY's median_otsu.

    Uses the reference parameters (vol_idx over the first two volumes, no
    autocrop). Returns a boolean ndarray mask on the spatial grid.
    """
    from dipy.segment.mask import median_otsu

    _, mask = median_otsu(
        data,
        vol_idx=[0, 1],
        median_radius=radius,
        numpass=numpass,
        autocrop=False,
        dilate=dilate,
    )
    return mask


def run_fwe(
    dwi_file: Path,
    bval_file: Path,
    bvec_file: Path,
    mask_file: Optional[Path],
    output_dir: Path,
    mask_fallback: str = "median_otsu",
    median_otsu_radius: int = 4,
    median_otsu_numpass: int = 2,
    median_otsu_dilate: int = 1,
) -> dict:
    """Run Free Water Elimination using DIPY.

    When *mask_file* is None (or missing) and *mask_fallback* is ``'median_otsu'``,
    a brain mask is self-generated so FWE can run standalone. When *mask_fallback*
    is ``'none'`` and no mask is available, a ValueError is raised. Note the two
    mask paths produce slightly different masks.

    Args:
        dwi_file: Path to preprocessed DWI NIfTI.
        bval_file: Path to b-values file.
        bvec_file: Path to b-vectors file.
        mask_file: Path to brain mask, or None to trigger the fallback.
        output_dir: Output directory for FWE results.
        mask_fallback: 'median_otsu' | 'none'.
        median_otsu_radius: median_otsu median_radius.
        median_otsu_numpass: median_otsu numpass.
        median_otsu_dilate: median_otsu dilate.

    Returns:
        Dict with output file paths.
    """
    logger = get_logger()

    logger.info("  Running Free Water Elimination (DIPY)")

    from dipy.core.gradients import gradient_table
    from dipy.io import read_bvals_bvecs
    from dipy.reconst.fwdti import FreeWaterTensorModel

    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    img = nib.load(dwi_file)
    data = img.get_fdata()
    affine = img.affine

    # Resolve brain mask (provided vs self-generated fallback)
    if mask_file is not None and Path(mask_file).exists():
        mask = nib.load(str(mask_file)).get_fdata() > 0
    elif mask_fallback == "median_otsu":
        logger.info("    No mask provided; generating brain mask via median_otsu")
        mask = _median_otsu_mask(
            data, median_otsu_radius, median_otsu_numpass, median_otsu_dilate
        )
    else:
        raise ValueError(
            f"No brain mask available for FWE and mask_fallback={mask_fallback!r} "
            "(set mask_fallback='median_otsu' to auto-generate one)"
        )

    # Load gradients
    bvals, bvecs = read_bvals_bvecs(str(bval_file), str(bvec_file))
    gtab = gradient_table(bvals=bvals, bvecs=bvecs)

    # Fit Free Water Tensor Model
    logger.info("    Fitting Free-Water Tensor Model...")
    fwdti_model = FreeWaterTensorModel(gtab)
    fwdti_fit = fwdti_model.fit(data, mask=mask)

    # Extract metrics
    outputs = {}

    # Free-water corrected DTI metrics
    metrics = {
        "FW_FA": fwdti_fit.fa,
        "FW_MD": fwdti_fit.md,
        "FW_AD": fwdti_fit.ad,
        "FW_RD": fwdti_fit.rd,
        "FW_F": fwdti_fit.f,  # Free water fraction
    }

    for name, data_array in metrics.items():
        out_path = output_dir / f"{name}.nii.gz"
        out_img = nib.Nifti1Image(data_array.astype(np.float32), affine)
        nib.save(out_img, out_path)
        outputs[name] = str(out_path)
        logger.info(f"    Saved: {name}.nii.gz")

    return outputs


def run_tti(
    dwi_file: Path,
    bval_file: Path,
    bvec_file: Path,
    mask_file: Path,
    output_dir: Path,
    method: str = "Anisotropic",
    shells: List[int] = None,
    threads: int = 1
) -> dict:
    """Run Tissue Tensor Imaging using QIT.

    Args:
        dwi_file: Path to preprocessed DWI NIfTI.
        bval_file: Path to b-values file.
        bvec_file: Path to b-vectors file.
        mask_file: Path to brain mask.
        output_dir: Output directory for TTI results.
        method: BiTensor fitting method (Anisotropic, Isotropic).
        shells: List of b-value shells.
        threads: Number of threads.

    Returns:
        Dict with output file paths.
    """
    logger = get_logger()

    logger.info("  Running Tissue Tensor Imaging (QIT)")

    output_dir.mkdir(parents=True, exist_ok=True)

    if shells is None:
        shells = [0, 1500, 3000]

    # Create gradients file
    gradients_file = output_dir / "Gradients.b"
    cmd = (
        f"qit GradientsCreate "
        f"--bvecs {bvec_file} "
        f"--bvals {bval_file} "
        f"--output {gradients_file}"
    )
    run_command(cmd)

    # Match gradients to DWI
    gradients_cor = output_dir / "GradientsCor.b"
    cmd = (
        f"qit GradientsMatch "
        f"--input {gradients_file} "
        f"--dwi {dwi_file} "
        f"--output {gradients_cor}"
    )
    run_command(cmd)

    # Run BiTensor fitting
    output_bti = output_dir / "Result.bti"
    shells_str = ",".join(str(s) for s in shells)

    logger.info(f"    Fitting BiTensor model (method={method}, shells={shells_str})...")
    cmd = (
        f"qit VolumeBiTensorFit "
        f"--input {dwi_file} "
        f"--gradients {gradients_cor} "
        f"--output {output_bti} "
        f"--method {method} "
        f"--shells {shells_str} "
        f"--mask {mask_file} "
        f"--cost RMSE "
        f"--threads {threads}"
    )
    run_command(cmd)

    logger.info(f"    Saved: Result.bti")

    return {
        "bti_file": str(output_bti),
        "gradients": str(gradients_cor),
    }


def run_alps(
    fa_file: Path,
    output_dir: Path,
    idio_home: Optional[Path] = None
) -> dict:
    """Run ALPS (Along Perivascular Spaces) analysis.

    Args:
        fa_file: Path to FA map.
        output_dir: Output directory for ALPS results.
        idio_home: Path to iDIO installation (for ALPS script).

    Returns:
        Dict with ALPS results.
    """
    logger = get_logger()

    logger.info("  Running ALPS analysis")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Find tensor file (should be alongside FA)
    fa_dir = fa_file.parent
    tensor_candidates = list(fa_dir.glob("*tensor*.nii.gz"))

    if not tensor_candidates:
        # Try to find in iDIO output
        tensor_candidates = list(fa_dir.parent.glob("**/Process_tensor.nii.gz"))

    if not tensor_candidates:
        logger.warning("    Tensor file not found, skipping ALPS")
        return {"error": "Tensor file not found"}

    tensor_file = tensor_candidates[0]

    # Find ALPS script (no hardcoded install paths)
    if idio_home is None:
        env_home = os.environ.get("iDIO_HOME")
        if env_home:
            idio_home = Path(env_home)
        else:
            logger.warning("    iDIO_HOME not set; cannot locate ALPS script")
            return {
                "error": "iDIO_HOME not set (pass tool_paths.idio_home or export iDIO_HOME)"
            }

    alps_script = idio_home / "ALPS" / "11_regFA_CalALPS.sh"

    if not alps_script.exists():
        logger.warning(f"    ALPS script not found: {alps_script}")
        return {"error": f"ALPS script not found: {alps_script}"}

    # Run ALPS script, exporting EA_HOME (the iDIO ALPS dir) into the subprocess env
    ea_home = idio_home / "ALPS"
    cmd = f"bash {alps_script} -o {output_dir} -i {fa_file} -t {tensor_file}"
    run_command(cmd, env={"EA_HOME": str(ea_home)})

    # Find output file
    alps_output = output_dir / "ALPS_index.csv"
    if alps_output.exists():
        logger.info(f"    Saved: ALPS_index.csv")
        return {"alps_file": str(alps_output)}

    return {"output_dir": str(output_dir)}


def analyze_subject(
    subject_path: Path,
    threads: int,
    config: GlymConfig,
    modules: Optional[List[str]] = None,
    capabilities: Optional[SubjectCapabilities] = None
) -> SubjectResult:
    """Run DWI analyses for a single subject.

    Args:
        subject_path: Path to subject BIDS directory.
        threads: Number of threads.
        config: glym configuration.
        modules: Optional list of modules to run. If None, use config.
        capabilities: Pre-computed capabilities. If None, will validate.

    Returns:
        SubjectResult with analysis outcomes.
    """
    logger = get_logger()

    subject_id = subject_path.name
    subject_dir = config.subject_dir(subject_id)

    logger.info(f"Analyzing DWI for {subject_id}")

    # Get or compute capabilities
    if capabilities is None:
        capabilities = validate_subject(subject_path)

    result = SubjectResult(
        subject_id=subject_id,
        status="completed",
        capabilities=capabilities,
        warnings=capabilities.warnings.copy(),
    )

    # Find preprocessed DWI files
    preprocess_dir = subject_dir / "preprocess"
    idio_preprocess = subject_dir / "idio" / "Preprocessed_data"

    # Try to find DWI files
    dwi_file = None
    bval_file = None
    bvec_file = None
    mask_file = None

    for search_dir in [preprocess_dir, idio_preprocess]:
        if search_dir.exists():
            dwi_candidates = list(search_dir.glob("dwi_preprocessed.nii.gz"))
            if dwi_candidates:
                dwi_file = dwi_candidates[0]
                bval_file = search_dir / "dwi_preprocessed.bval"
                bvec_file = search_dir / "dwi_preprocessed.bvec"
                mask_file = search_dir / "T1w_mask_inDWIspace.nii.gz"
                break

    if dwi_file is None or not dwi_file.exists():
        result.status = "failed"
        result.errors.append("Preprocessed DWI not found")
        return result

    mask_available = mask_file is not None and mask_file.exists()
    if not mask_available:
        # Try alternative mask locations
        alt_masks = [
            idio_preprocess / "T1w_mask_inDWIspace.nii.gz",
            subject_dir / "idio" / "4_T1preproc" / "T1maskindwispace.nii.gz",
        ]
        for alt in alt_masks:
            if alt.exists():
                mask_file = alt
                mask_available = True
                break

    if not mask_available:
        # FWE can self-generate a mask (median_otsu); TTI/ALPS still need one.
        mask_file = None
        result.warnings.append("Brain mask not found; FWE will use median_otsu fallback")

    # Determine which modules to run based on config
    dwi_config = config.analyze_dwi

    want_fwe = dwi_config.fwe.enabled
    want_tti = dwi_config.tti.enabled
    want_alps = dwi_config.alps.enabled

    # Override with modules list if provided
    if modules is not None:
        want_fwe = "fwe" in modules
        want_tti = "tti" in modules
        want_alps = "alps" in modules

    # Run FWE (if capable)
    if want_fwe:
        if capabilities.can_run_fwe:
            try:
                fwe_dir = subject_dir / "fwe"
                fwe_cfg = dwi_config.fwe
                fwe_outputs = run_fwe(
                    dwi_file, bval_file, bvec_file, mask_file, fwe_dir,
                    mask_fallback=fwe_cfg.mask_fallback,
                    median_otsu_radius=fwe_cfg.median_otsu_radius,
                    median_otsu_numpass=fwe_cfg.median_otsu_numpass,
                    median_otsu_dilate=fwe_cfg.median_otsu_dilate,
                )
                result.analyses["fwe"] = AnalysisResult(
                    status="completed",
                    outputs=list(fwe_outputs.values()),
                )
            except Exception as e:
                result.analyses["fwe"] = AnalysisResult(
                    status="failed",
                    reason=str(e),
                )
        else:
            result.analyses["fwe"] = AnalysisResult(
                status="auto_disabled",
                reason=f"Requires 2+ shells, found {capabilities.dwi.num_shells}",
            )

    # Run TTI (if capable)
    if want_tti:
        if not mask_available:
            result.analyses["tti"] = AnalysisResult(
                status="skipped",
                reason="Brain mask not found (required for QIT BiTensor fit)",
            )
        elif capabilities.can_run_tti:
            try:
                tti_dir = subject_dir / "tti"
                tti_outputs = run_tti(
                    dwi_file, bval_file, bvec_file, mask_file, tti_dir,
                    method=dwi_config.tti.method,
                    shells=dwi_config.tti.shells,
                    threads=threads
                )
                result.analyses["tti"] = AnalysisResult(
                    status="completed",
                    outputs=list(tti_outputs.values()),
                )
            except Exception as e:
                result.analyses["tti"] = AnalysisResult(
                    status="failed",
                    reason=str(e),
                )
        else:
            result.analyses["tti"] = AnalysisResult(
                status="auto_disabled",
                reason=f"Requires 2+ shells, found {capabilities.dwi.num_shells}",
            )

    # Run ALPS (if capable)
    if want_alps:
        if capabilities.can_run_alps:
            # Find FA file
            fa_file = preprocess_dir / "FA.nii.gz"
            if not fa_file.exists():
                fa_candidates = list((subject_dir / "idio" / "5_DTIFIT").glob("*FA.nii.gz"))
                if fa_candidates:
                    fa_file = fa_candidates[0]

            if fa_file.exists():
                try:
                    alps_dir = subject_dir / "alps"
                    idio_home = None
                    if config.tool_paths.idio_home:
                        idio_home = Path(config.tool_paths.idio_home)
                    alps_outputs = run_alps(fa_file, alps_dir, idio_home)

                    if "error" in alps_outputs:
                        result.analyses["alps"] = AnalysisResult(
                            status="failed",
                            reason=alps_outputs["error"],
                        )
                    else:
                        result.analyses["alps"] = AnalysisResult(
                            status="completed",
                            outputs=list(alps_outputs.values()),
                        )
                except Exception as e:
                    result.analyses["alps"] = AnalysisResult(
                        status="failed",
                        reason=str(e),
                    )
            else:
                result.analyses["alps"] = AnalysisResult(
                    status="skipped",
                    reason="FA file not found",
                )
        else:
            result.analyses["alps"] = AnalysisResult(
                status="auto_disabled",
                reason="No suitable b-value shell for ALPS",
            )

    # Run regional territory analysis (if enabled)
    if dwi_config.regional.enabled:
        try:
            from .regional import run_regional
            regional_result = run_regional(subject_id, config, config.derivatives_dir)
            outputs = (list(regional_result.masks.values())
                       + list(regional_result.stats_files))
            result.analyses["regional"] = AnalysisResult(
                status="completed",
                outputs=outputs,
            )
        except Exception as e:
            result.analyses["regional"] = AnalysisResult(
                status="failed",
                reason=str(e),
            )

    logger.info(f"  DWI analysis complete for {subject_id}")

    return result


def run_analyze_dwi(
    config: GlymConfig,
    modules: Optional[List[str]] = None
) -> PipelineReport:
    """Run DWI-based analyses for all subjects.

    Args:
        config: glym configuration.
        modules: Optional list of modules to run (fwe, tti, alps).

    Returns:
        PipelineReport with results.
    """
    from .validate import validate_all_subjects, print_compatibility_matrix
    from .report import save_reports

    logger = get_logger()

    report = PipelineReport(config_file=str(config.bids_dir))

    logger.info("Starting DWI analysis")
    logger.info(f"BIDS directory: {config.bids_dir}")

    # Check what's enabled
    dwi_config = config.analyze_dwi
    if modules:
        enabled = modules
    else:
        enabled = []
        if dwi_config.fwe.enabled:
            enabled.append("fwe")
        if dwi_config.tti.enabled:
            enabled.append("tti")
        if dwi_config.alps.enabled:
            enabled.append("alps")

    if not enabled:
        logger.info("No DWI analyses enabled, skipping")
        return report

    logger.info(f"Enabled analyses: {', '.join(enabled)}")

    # Upfront validation
    logger.info("\nValidating subjects...")
    capabilities = validate_all_subjects(config.bids_dir, config.exclude_subjects)
    print_compatibility_matrix(capabilities)

    if not capabilities:
        logger.warning("No subjects found")
        return report

    # Create capabilities lookup
    caps_lookup = {c.subject_id: c for c in capabilities}

    logger.info(f"Found {len(capabilities)} subjects for DWI analysis")
    logger.info("Proceeding with adjusted analyses...\n")

    # Find subjects
    subjects = find_bids_subjects(config.bids_dir, config.exclude_subjects)

    # Process each subject
    for subject_path in subjects:
        subject_id = subject_path.name
        caps = caps_lookup.get(subject_id)

        threads = config.threads_per_subject(len(subjects))

        try:
            result = analyze_subject(
                subject_path, threads, config, modules, caps
            )
            report.add_result(result)
        except Exception as e:
            logger.error(f"Failed processing {subject_id}: {e}")
            result = SubjectResult(
                subject_id=subject_id,
                status="failed",
                capabilities=caps,
                errors=[str(e)],
            )
            report.add_result(result)

    # Save reports
    text_path, json_path = save_reports(report, config.logs_dir)
    logger.info(f"\nReports saved:")
    logger.info(f"  Text: {text_path}")
    logger.info(f"  JSON: {json_path}")

    logger.info(f"\nDWI analysis complete. {report.subjects_processed} subjects processed.")

    return report
