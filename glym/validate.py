"""Data validation for glym pipeline."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import json

import numpy as np


# Validation thresholds
MIN_DIRECTIONS_DTI = 6
MIN_SHELLS_MULTISHELL = 2  # excluding b=0
RECOMMENDED_T1_RESOLUTION = 1.5  # mm
ALPS_BVALUE_RANGE = (700, 1600)  # ALPS runs with a shell in this range
ALPS_USUAL_BVALUE_RANGE = (800, 1200)  # outside this range it runs with a warning
BVALUE_CLUSTER_THRESHOLD = 100  # for grouping b-values into shells


@dataclass
class DWIInfo:
    """DWI acquisition information extracted from BIDS files."""
    has_dwi: bool = False
    bval_file: Optional[Path] = None
    bvec_file: Optional[Path] = None
    dwi_file: Optional[Path] = None
    json_file: Optional[Path] = None

    shells: List[int] = field(default_factory=list)  # unique b-values
    num_shells: int = 0  # excluding b=0
    directions_per_shell: Dict[int, int] = field(default_factory=dict)
    total_directions: int = 0  # excluding b=0

    has_phase_encoding: bool = False
    phase_encoding_direction: Optional[str] = None


@dataclass
class T1Info:
    """T1w acquisition information extracted from BIDS files."""
    has_t1: bool = False
    t1_file: Optional[Path] = None
    json_file: Optional[Path] = None

    resolution_mm: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    dimensions: Tuple[int, int, int] = (0, 0, 0)


@dataclass
class SubjectCapabilities:
    """What analyses a subject's data can support."""
    subject_id: str
    subject_path: Path

    # Extracted info
    dwi: DWIInfo = field(default_factory=DWIInfo)
    t1: T1Info = field(default_factory=T1Info)

    # What can run
    can_run_dti: bool = False
    can_run_fwe: bool = False
    can_run_tti: bool = False
    can_run_alps: bool = False
    can_run_pvs: bool = False

    # Issues found
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


@dataclass
class AnalysisResult:
    """Result of a single analysis for a subject."""
    status: str  # "completed", "auto_disabled", "skipped", "failed"
    reason: Optional[str] = None
    outputs: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "reason": self.reason,
            "outputs": self.outputs,
        }


@dataclass
class SubjectResult:
    """Processing result for a subject."""
    subject_id: str
    status: str  # "completed", "partial", "failed", "skipped"
    capabilities: Optional[SubjectCapabilities] = None
    analyses: Dict[str, AnalysisResult] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        result = {
            "status": self.status,
            "analyses": {k: v.to_dict() for k, v in self.analyses.items()},
            "warnings": self.warnings,
            "errors": self.errors,
        }
        if self.capabilities:
            result["capabilities"] = {
                "num_shells": self.capabilities.dwi.num_shells,
                "shells": self.capabilities.dwi.shells,
                "total_directions": self.capabilities.dwi.total_directions,
                "has_phase_encoding": self.capabilities.dwi.has_phase_encoding,
                "t1_resolution_mm": list(self.capabilities.t1.resolution_mm),
            }
        return result


def cluster_bvalues(bvals: np.ndarray, threshold: int = BVALUE_CLUSTER_THRESHOLD) -> Dict[int, List[int]]:
    """Group b-values into shells based on threshold.

    Args:
        bvals: Array of b-values.
        threshold: Maximum difference to consider same shell.

    Returns:
        Dict mapping shell b-value to list of indices.
    """
    shells = {}

    for idx, bval in enumerate(bvals):
        bval = int(round(bval))

        # Find existing shell within threshold
        matched_shell = None
        for shell_bval in shells:
            if abs(bval - shell_bval) <= threshold:
                matched_shell = shell_bval
                break

        if matched_shell is not None:
            shells[matched_shell].append(idx)
        else:
            shells[bval] = [idx]

    return shells


def extract_dwi_info(subject_path: Path) -> DWIInfo:
    """Extract DWI information from BIDS subject directory.

    Args:
        subject_path: Path to subject BIDS directory (e.g., bids/sub-001).

    Returns:
        DWIInfo with extracted metadata.
    """
    info = DWIInfo()
    dwi_dir = subject_path / "dwi"

    if not dwi_dir.exists():
        return info

    # Find DWI files
    dwi_files = list(dwi_dir.glob("*_dwi.nii.gz"))
    if not dwi_files:
        dwi_files = list(dwi_dir.glob("*_dwi.nii"))

    if not dwi_files:
        return info

    info.dwi_file = dwi_files[0]
    info.has_dwi = True

    # Find bval/bvec
    stem = info.dwi_file.name.replace(".nii.gz", "").replace(".nii", "")
    info.bval_file = dwi_dir / f"{stem}.bval"
    info.bvec_file = dwi_dir / f"{stem}.bvec"
    info.json_file = dwi_dir / f"{stem}.json"

    # Also check without _dwi suffix
    if not info.bval_file.exists():
        bval_candidates = list(dwi_dir.glob("*.bval"))
        if bval_candidates:
            info.bval_file = bval_candidates[0]

    if not info.bvec_file.exists():
        bvec_candidates = list(dwi_dir.glob("*.bvec"))
        if bvec_candidates:
            info.bvec_file = bvec_candidates[0]

    # Parse bval file
    if info.bval_file and info.bval_file.exists():
        try:
            bvals = np.loadtxt(info.bval_file)
            bvals = bvals.flatten()

            # Cluster into shells
            shells = cluster_bvalues(bvals)
            info.shells = sorted(shells.keys())
            info.directions_per_shell = {k: len(v) for k, v in shells.items()}

            # Count shells excluding b=0
            info.num_shells = len([s for s in info.shells if s > 50])

            # Count directions excluding b=0
            info.total_directions = sum(
                len(v) for k, v in shells.items() if k > 50
            )
        except Exception:
            pass

    # Parse JSON for phase encoding
    if info.json_file and info.json_file.exists():
        try:
            with open(info.json_file) as f:
                metadata = json.load(f)

            pe_dir = metadata.get("PhaseEncodingDirection")
            if pe_dir:
                info.has_phase_encoding = True
                info.phase_encoding_direction = pe_dir
        except Exception:
            pass

    return info


def extract_t1_info(subject_path: Path) -> T1Info:
    """Extract T1w information from BIDS subject directory.

    Args:
        subject_path: Path to subject BIDS directory.

    Returns:
        T1Info with extracted metadata.
    """
    import nibabel as nib

    info = T1Info()
    anat_dir = subject_path / "anat"

    if not anat_dir.exists():
        return info

    # Find T1w files
    t1_files = list(anat_dir.glob("*_T1w.nii.gz"))
    if not t1_files:
        t1_files = list(anat_dir.glob("*_T1w.nii"))

    if not t1_files:
        return info

    info.t1_file = t1_files[0]
    info.has_t1 = True

    # Find JSON sidecar
    stem = info.t1_file.name.replace(".nii.gz", "").replace(".nii", "")
    info.json_file = anat_dir / f"{stem}.json"

    # Extract resolution from NIfTI header
    try:
        img = nib.load(info.t1_file)
        pixdim = img.header.get_zooms()[:3]
        info.resolution_mm = tuple(float(p) for p in pixdim)
        info.dimensions = img.shape[:3]
    except Exception:
        pass

    return info


def validate_subject(subject_path: Path) -> SubjectCapabilities:
    """Validate a subject and determine what analyses can run.

    Args:
        subject_path: Path to subject BIDS directory.

    Returns:
        SubjectCapabilities with validation results.
    """
    subject_id = subject_path.name
    caps = SubjectCapabilities(
        subject_id=subject_id,
        subject_path=subject_path,
    )

    # Extract metadata
    caps.dwi = extract_dwi_info(subject_path)
    caps.t1 = extract_t1_info(subject_path)

    # Check file completeness
    if not caps.dwi.has_dwi:
        caps.errors.append("No DWI data found")
    elif not caps.dwi.bval_file or not caps.dwi.bval_file.exists():
        caps.errors.append("Missing .bval file")
    elif not caps.dwi.bvec_file or not caps.dwi.bvec_file.exists():
        caps.errors.append("Missing .bvec file")

    if not caps.t1.has_t1:
        caps.errors.append("No T1w data found")

    # Determine DTI capability
    if caps.dwi.has_dwi and caps.dwi.total_directions >= MIN_DIRECTIONS_DTI:
        caps.can_run_dti = True
    elif caps.dwi.has_dwi and caps.dwi.total_directions > 0:
        caps.warnings.append(
            f"Only {caps.dwi.total_directions} DWI directions "
            f"(minimum {MIN_DIRECTIONS_DTI} for DTI)"
        )

    # Determine FWE/TTI capability (need multi-shell)
    if caps.dwi.has_dwi and caps.dwi.num_shells >= MIN_SHELLS_MULTISHELL:
        caps.can_run_fwe = True
        caps.can_run_tti = True
    elif caps.dwi.has_dwi and caps.dwi.num_shells > 0:
        shells_str = ", ".join(f"b={s}" for s in caps.dwi.shells if s > 50)
        caps.warnings.append(
            f"Single-shell DWI ({shells_str}) - FWE, TTI require {MIN_SHELLS_MULTISHELL}+ shells"
        )

    # Determine ALPS capability
    if caps.can_run_dti:
        low, high = ALPS_BVALUE_RANGE
        usual_low, usual_high = ALPS_USUAL_BVALUE_RANGE
        alps_shells = [s for s in caps.dwi.shells if low <= s <= high]
        if not alps_shells:
            caps.warnings.append(
                f"No shell between b={low} and b={high} found for ALPS "
                f"(available: {[s for s in caps.dwi.shells if s > 50]})"
            )
        else:
            caps.can_run_alps = True
            if not any(usual_low <= s <= usual_high for s in alps_shells):
                caps.warnings.append(
                    f"ALPS uses shell(s) {alps_shells}, outside the usual "
                    f"b={usual_low}-{usual_high}; the index depends on the b-value, "
                    "so do not compare it with values from b~1000 data"
                )

    # Determine PVS capability
    if caps.t1.has_t1:
        caps.can_run_pvs = True

        # Check resolution
        max_res = max(caps.t1.resolution_mm) if caps.t1.resolution_mm[0] > 0 else 0
        if max_res > RECOMMENDED_T1_RESOLUTION:
            caps.warnings.append(
                f"T1w resolution {max_res:.2f}mm "
                f"(recommended ≤{RECOMMENDED_T1_RESOLUTION}mm for PVS)"
            )

    # Check phase encoding
    if caps.dwi.has_dwi and not caps.dwi.has_phase_encoding:
        caps.warnings.append("No phase encoding info in JSON - topup may not run optimally")

    return caps


def validate_all_subjects(
    bids_dir: Path,
    exclude_subjects: Optional[List[str]] = None
) -> List[SubjectCapabilities]:
    """Validate all subjects in a BIDS directory.

    Args:
        bids_dir: Path to BIDS dataset root.
        exclude_subjects: Subject IDs to exclude.

    Returns:
        List of SubjectCapabilities for each subject.
    """
    from .utils.parallel import find_bids_subjects

    subjects = find_bids_subjects(bids_dir, exclude_subjects)

    capabilities = []
    for subject_path in subjects:
        caps = validate_subject(subject_path)
        capabilities.append(caps)

    return capabilities


def print_compatibility_matrix(capabilities: List[SubjectCapabilities]) -> None:
    """Print a compatibility matrix to the console.

    Args:
        capabilities: List of SubjectCapabilities to display.
    """
    if not capabilities:
        print("No subjects found.")
        return

    # Header
    print(f"\nScanning {len(capabilities)} subjects for compatibility...\n")
    print("Subject Compatibility Matrix:")
    print("\u250c" + "\u2500" * 14 + "\u252c" + "\u2500" * 7 + "\u252c" + "\u2500" * 7 + "\u252c" + "\u2500" * 7 + "\u252c" + "\u2500" * 7 + "\u252c" + "\u2500" * 7 + "\u2510")
    print("\u2502 Subject      \u2502  DTI  \u2502  FWE  \u2502  TTI  \u2502 ALPS  \u2502  PVS  \u2502")
    print("\u251c" + "\u2500" * 14 + "\u253c" + "\u2500" * 7 + "\u253c" + "\u2500" * 7 + "\u253c" + "\u2500" * 7 + "\u253c" + "\u2500" * 7 + "\u253c" + "\u2500" * 7 + "\u2524")

    for caps in capabilities:
        # Truncate subject ID if too long
        subj = caps.subject_id[:12]

        def status_char(can_run: bool, has_data: bool) -> str:
            if not has_data:
                return "  -  "
            return "  \u2713  " if can_run else "  \u2717  "

        def status_char_with_warn(can_run: bool, has_data: bool, has_warning: bool) -> str:
            if not has_data:
                return "  -  "
            if can_run and has_warning:
                return "  \u26a0  "
            return "  \u2713  " if can_run else "  \u2717  "

        # Check for PVS warning (resolution)
        pvs_warning = any("T1w resolution" in w for w in caps.warnings)

        dti = status_char(caps.can_run_dti, caps.dwi.has_dwi)
        fwe = status_char(caps.can_run_fwe, caps.dwi.has_dwi)
        tti = status_char(caps.can_run_tti, caps.dwi.has_dwi)
        alps = status_char(caps.can_run_alps, caps.dwi.has_dwi)
        pvs = status_char_with_warn(caps.can_run_pvs, caps.t1.has_t1, pvs_warning)

        print(f"\u2502 {subj:<12} \u2502{dti}\u2502{fwe}\u2502{tti}\u2502{alps}\u2502{pvs}\u2502")

    print("\u2514" + "\u2500" * 14 + "\u2534" + "\u2500" * 7 + "\u2534" + "\u2500" * 7 + "\u2534" + "\u2500" * 7 + "\u2534" + "\u2500" * 7 + "\u2534" + "\u2500" * 7 + "\u2518")
    print("\nLegend: \u2713 = enabled, \u2717 = auto-disabled, - = no data, \u26a0 = warning\n")

    # Print issues
    issues = []
    for caps in capabilities:
        for warning in caps.warnings:
            issues.append(f"  {caps.subject_id}: {warning}")
        for error in caps.errors:
            issues.append(f"  {caps.subject_id}: {error}")

    if issues:
        print("Issues detected:")
        for issue in issues:
            print(issue)
        print()