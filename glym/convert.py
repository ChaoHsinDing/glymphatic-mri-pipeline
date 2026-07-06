"""DICOM to BIDS conversion module.

De-identification note: conversion relies on dcm2niix's default anonymization,
which strips patient-identity fields but does NOT remove institution/scanner/
free-text fields (InstitutionName, StationName, DeviceSerialNumber, ProtocolName,
SeriesDescription, ...). If your source DICOMs carry identifiers in those fields,
scrub the emitted JSON sidecars separately (see ``examples/example-study`` for a
scrubbing helper).
"""

import fnmatch
import json
import re
import shutil
from pathlib import Path
from typing import List, Optional, Tuple

from .config import GlymConfig
from .utils.logging import get_logger
from .utils.subprocess import run_command


def _dwi_sibling(nii_path: Path, ext: str) -> Path:
    """Return the sibling file of a DWI NIfTI with a new extension.

    Strips a trailing ``.nii.gz`` or ``.nii`` and appends *ext* (e.g. ``.bval``).
    """
    name = nii_path.name
    for suf in (".nii.gz", ".nii"):
        if name.endswith(suf):
            stem = name[: -len(suf)]
            break
    else:
        stem = nii_path.stem
    return nii_path.parent / f"{stem}{ext}"


def _paste_columns(inputs: List[Path], out_path: Path) -> None:
    """Horizontally concatenate whitespace tables line-by-line (like ``paste -d ' '``).

    Used to merge ``.bval`` (1 row) and ``.bvec`` (3 rows) files across shells.
    """
    contents = []
    for f in inputs:
        with open(f) as fh:
            contents.append([ln.rstrip("\n") for ln in fh.readlines()])
    n_lines = max((len(c) for c in contents), default=0)
    merged = []
    for i in range(n_lines):
        parts = [c[i] if i < len(c) else "" for c in contents]
        merged.append(" ".join(p for p in parts if p != "").strip())
    with open(out_path, "w") as fh:
        fh.write("\n".join(merged) + "\n")


def merge_dwi_shells(series: List[Path], out_prefix: Path) -> Path:
    """Merge separate single-shell DWI acquisitions into one 4D series.

    Concatenates the NIfTI volumes with ``fslmerge -t`` (in order) and pastes the
    matching ``.bval``/``.bvec`` columns; the ``.json`` sidecar is copied from the
    first series. Each element of *series* is a ``.nii.gz`` whose ``.bval``/``.bvec``/
    ``.json`` siblings share its stem.

    Returns the path of the merged ``<out_prefix>.nii.gz``.
    """
    logger = get_logger()
    if len(series) < 2:
        raise ValueError(
            f"merge_dwi_shells requires at least 2 series, got {len(series)}"
        )
    series = [Path(s) for s in series]
    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    out_nii = Path(str(out_prefix) + ".nii.gz")
    out_bval = Path(str(out_prefix) + ".bval")
    out_bvec = Path(str(out_prefix) + ".bvec")
    out_json = Path(str(out_prefix) + ".json")

    nii_inputs = " ".join(str(s) for s in series)
    logger.info(f"  Merging {len(series)} shells -> {out_nii.name}")
    run_command(f"fslmerge -t {out_nii} {nii_inputs}")

    _paste_columns([_dwi_sibling(s, ".bval") for s in series], out_bval)
    _paste_columns([_dwi_sibling(s, ".bvec") for s in series], out_bvec)

    first_json = _dwi_sibling(series[0], ".json")
    if first_json.exists():
        shutil.copy(first_json, out_json)

    return out_nii


def write_b0_series(b0_nii: Path, out_prefix: Path) -> Path:
    """Materialise a b0 (AP/PA) series with a trivial bval/bvec.

    Copies *b0_nii* to ``<out_prefix>.nii.gz`` and writes a single-``0`` bval and a
    three-line ``0`` bvec, matching the reference AP b0 handling. Returns the copied
    NIfTI path.
    """
    b0_nii = Path(b0_nii)
    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    out_nii = Path(str(out_prefix) + ".nii.gz")
    shutil.copy(b0_nii, out_nii)
    Path(str(out_prefix) + ".bval").write_text("0\n")
    Path(str(out_prefix) + ".bvec").write_text("0\n0\n0\n")

    b0_json = _dwi_sibling(b0_nii, ".json")
    if b0_json.exists():
        shutil.copy(b0_json, Path(str(out_prefix) + ".json"))

    return out_nii


def find_shell_series(search_dir: Path, patterns: List[str]) -> List[Path]:
    """Resolve shell-series NIfTIs under *search_dir* matching *patterns* (in order).

    Only ``.nii.gz`` files are returned. Patterns are glob expressions applied in the
    given order; matches within a pattern are sorted by name.
    """
    search_dir = Path(search_dir)
    series: List[Path] = []
    for pat in patterns:
        matches = sorted(
            p for p in search_dir.glob(pat) if p.name.endswith(".nii.gz")
        )
        series.extend(matches)
    return series


def merge_shells_for_subject(config: GlymConfig, dwi_dir: Path, subject_id: str) -> Optional[Path]:
    """Merge a subject's configured shell series (and optional b0) inside *dwi_dir*.

    Returns the merged ``<subject_id>_dwi.nii.gz`` path, or ``None`` when fewer than
    two shell series match ``config.convert.shell_series_patterns``.
    """
    logger = get_logger()
    conv = config.convert
    dwi_dir = Path(dwi_dir)

    series = find_shell_series(dwi_dir, conv.shell_series_patterns)
    if len(series) < 2:
        logger.warning(
            f"  merge_shells: <2 shell series matched in {dwi_dir}, skipping"
        )
        return None

    merged = merge_dwi_shells(series, dwi_dir / f"{subject_id}_dwi")

    if conv.b0_series_pattern:
        b0_matches = find_shell_series(dwi_dir, [conv.b0_series_pattern])
        if b0_matches:
            write_b0_series(b0_matches[0], dwi_dir / f"{subject_id}_b0")

    return merged


def _post_convert_merge(config: GlymConfig) -> None:
    """Run the multi-shell merge for every subject when enabled in config."""
    if not config.convert.merge_shells:
        return
    for subj_dir in sorted(config.bids_dir.glob("sub-*")):
        dwi_dir = subj_dir / "dwi"
        if dwi_dir.is_dir():
            merge_shells_for_subject(config, dwi_dir, subj_dir.name)


def find_dicom_dirs(dicom_root: Path, patterns: dict, skip_patterns: List[str]) -> List[Tuple[Path, str]]:
    """Find DICOM directories matching T1 or DWI patterns.

    Args:
        dicom_root: Root directory to search.
        patterns: Dict with 't1' and 'dwi' glob patterns.
        skip_patterns: Patterns to skip.

    Returns:
        List of (dicom_path, modality) tuples.
    """
    logger = get_logger()
    results = []

    # Find all directories containing DICOM files
    dicom_dirs = set()
    for ext in ["*.dcm", "*.DCM", "*.IMA", "*.ima"]:
        for f in dicom_root.rglob(ext):
            dicom_dirs.add(f.parent)

    for dicom_dir in sorted(dicom_dirs):
        dir_name = dicom_dir.name

        # Check skip patterns
        should_skip = any(fnmatch.fnmatch(dir_name, p) for p in skip_patterns)
        if should_skip:
            logger.debug(f"Skipping {dir_name} (matches skip pattern)")
            continue

        # Check T1 pattern
        if fnmatch.fnmatch(dir_name, patterns.get("t1", "T1*")):
            results.append((dicom_dir, "t1"))
            continue

        # Check DWI pattern
        if fnmatch.fnmatch(dir_name, patterns.get("dwi", "DTI*")):
            results.append((dicom_dir, "dwi"))
            continue

    return results


def extract_subject_id(dicom_path: Path, dicom_root: Path) -> Optional[str]:
    """Extract subject ID from DICOM path.

    Assumes structure like: dicom_root/subject_id/session/scan/files

    Args:
        dicom_path: Path to DICOM directory.
        dicom_root: Root DICOM directory.

    Returns:
        Subject ID string or None.
    """
    try:
        relative = dicom_path.relative_to(dicom_root)
        parts = relative.parts
        if len(parts) >= 1:
            subject_id = parts[0]
            # Clean up subject ID to be BIDS-compliant
            subject_id = re.sub(r"[^a-zA-Z0-9]", "", subject_id)
            if not subject_id.startswith("sub-"):
                subject_id = f"sub-{subject_id}"
            return subject_id
    except ValueError:
        pass
    return None


def run_dcm2niix(dicom_dir: Path, output_dir: Path, filename_format: str = "%p_%s") -> bool:
    """Run dcm2niix on a DICOM directory.

    Args:
        dicom_dir: Directory containing DICOM files.
        output_dir: Output directory for NIfTI files.
        filename_format: Output filename format.

    Returns:
        True if successful, False otherwise.
    """
    logger = get_logger()

    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "dcm2niix",
        "-z", "y",  # Compress output
        "-o", str(output_dir),
        "-f", filename_format,
        str(dicom_dir)
    ]

    try:
        run_command(cmd)
        return True
    except Exception as e:
        logger.error(f"dcm2niix failed: {e}")
        return False


def organize_to_bids(
    nifti_files: List[Path],
    bids_dir: Path,
    subject_id: str,
    modality: str
) -> None:
    """Organize NIfTI files into BIDS structure.

    Args:
        nifti_files: List of NIfTI files to organize.
        bids_dir: BIDS dataset root.
        subject_id: Subject identifier (e.g., "sub-001").
        modality: "t1" or "dwi".
    """
    logger = get_logger()

    if modality == "t1":
        out_dir = bids_dir / subject_id / "anat"
        out_dir.mkdir(parents=True, exist_ok=True)

        for f in nifti_files:
            if f.suffix == ".gz" or f.suffix == ".nii":
                new_name = f"{subject_id}_T1w.nii.gz" if f.name.endswith(".nii.gz") else f"{subject_id}_T1w.nii"
                dest = out_dir / new_name
                f.rename(dest)
                logger.info(f"  Moved {f.name} -> {dest}")
            elif f.suffix == ".json":
                dest = out_dir / f"{subject_id}_T1w.json"
                f.rename(dest)

    elif modality == "dwi":
        out_dir = bids_dir / subject_id / "dwi"
        out_dir.mkdir(parents=True, exist_ok=True)

        for f in nifti_files:
            # Determine the output name based on file extension
            suffix = "".join(f.suffixes)  # e.g., ".nii.gz"

            if ".nii" in suffix:
                dest = out_dir / f"{subject_id}_dwi.nii.gz"
            elif f.suffix == ".bval":
                dest = out_dir / f"{subject_id}_dwi.bval"
            elif f.suffix == ".bvec":
                dest = out_dir / f"{subject_id}_dwi.bvec"
            elif f.suffix == ".json":
                dest = out_dir / f"{subject_id}_dwi.json"
            else:
                continue

            if not dest.exists():
                f.rename(dest)
                logger.info(f"  Moved {f.name} -> {dest}")


def convert_subject(
    dicom_dirs: List[Tuple[Path, str]],
    bids_dir: Path,
    subject_id: str,
    temp_dir: Path
) -> bool:
    """Convert all DICOM directories for a single subject.

    Args:
        dicom_dirs: List of (dicom_path, modality) for this subject.
        bids_dir: BIDS dataset root.
        subject_id: Subject identifier.
        temp_dir: Temporary directory for dcm2niix output.

    Returns:
        True if successful, False otherwise.
    """
    logger = get_logger()

    for dicom_dir, modality in dicom_dirs:
        logger.info(f"Converting {modality}: {dicom_dir.name}")

        # Create temp output directory
        temp_out = temp_dir / subject_id / modality
        temp_out.mkdir(parents=True, exist_ok=True)

        # Run dcm2niix
        if not run_dcm2niix(dicom_dir, temp_out):
            return False

        # Find output files
        nifti_files = list(temp_out.glob("*"))

        # Organize into BIDS
        organize_to_bids(nifti_files, bids_dir, subject_id, modality)

    return True


def run_convert(config: GlymConfig) -> None:
    """Run DICOM to BIDS conversion.

    Args:
        config: glym configuration.

    Raises:
        ValueError: If dicom_dir is not configured.
    """
    logger = get_logger()

    if not config.dicom_dir:
        raise ValueError("dicom_dir not specified in config")

    if not config.dicom_dir.exists():
        raise ValueError(f"DICOM directory does not exist: {config.dicom_dir}")

    logger.info(f"Converting DICOMs from: {config.dicom_dir}")
    logger.info(f"Output BIDS directory: {config.bids_dir}")

    # Create BIDS directory
    config.bids_dir.mkdir(parents=True, exist_ok=True)

    # Create temp directory for intermediate files
    temp_dir = config.derivatives_dir / ".temp_convert"
    temp_dir.mkdir(parents=True, exist_ok=True)

    # Find all DICOM directories
    dicom_dirs = find_dicom_dirs(
        config.dicom_dir,
        config.convert.patterns,
        config.convert.skip_patterns
    )

    if not dicom_dirs:
        logger.warning("No DICOM directories found matching patterns")
        return

    logger.info(f"Found {len(dicom_dirs)} DICOM directories to convert")

    # Group by subject
    subjects = {}
    for dicom_path, modality in dicom_dirs:
        subject_id = extract_subject_id(dicom_path, config.dicom_dir)
        if subject_id:
            if subject_id not in subjects:
                subjects[subject_id] = []
            subjects[subject_id].append((dicom_path, modality))

    # Convert each subject
    for subject_id, dirs in sorted(subjects.items()):
        logger.info(f"\nProcessing {subject_id}")

        # Check exclusions
        if any(fnmatch.fnmatch(subject_id, p) for p in config.exclude_subjects):
            logger.info(f"  Skipping (excluded)")
            continue

        if not convert_subject(dirs, config.bids_dir, subject_id, temp_dir):
            raise RuntimeError(f"Conversion failed for {subject_id}")

    # Cleanup temp directory
    import shutil
    shutil.rmtree(temp_dir, ignore_errors=True)

    # Optional: merge separate single-shell acquisitions into one series
    _post_convert_merge(config)

    # Create dataset_description.json if it doesn't exist
    desc_file = config.bids_dir / "dataset_description.json"
    if not desc_file.exists():
        desc = {
            "Name": "glym dataset",
            "BIDSVersion": "1.6.0",
            "DatasetType": "raw"
        }
        with open(desc_file, "w") as f:
            json.dump(desc, f, indent=2)

    logger.info(f"\nConversion complete. {len(subjects)} subjects processed.")
