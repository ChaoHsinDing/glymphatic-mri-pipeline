"""Session-aware regional analysis wrapper for a longitudinal BIDS study.

Provides helpers for discovering completed preprocessing sessions, locating
per-subject stroke masks, reslicing lesion masks onto the T1 grid, and
building lesion-excluded white matter masks.

Part of the example-study reproducibility layer; consumes the installed
``glym`` package for FWE / ALPS / Frangi analysis.
"""

import argparse
import csv
import json
import os
import sys
import traceback
import numpy as np
import nibabel as nib
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from nibabel.processing import resample_from_to
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from glym.config import load_config
from glym.pvs.denoise import anlm_denoise
from glym.pvs.segment import create_wm_mask_for_pvs
from glym.pvs.threshold import apply_threshold
from glym.analyze_t1 import run_frangi_filter
from glym.analyze_dwi import run_fwe, run_alps
from glym.utils.logging import setup_logger
from glym.utils.parallel import calculate_threads
from glym.utils.subprocess import run_command

# ArterialAtlas_level2.nii uses bilateral (odd) labels.
ATLAS_LABELS = {"ACA": 1, "MCA": 3, "PCA": 5}  # legacy: Level-2 (deprecated, kept for tests)

# Level-1 ArterialAtlas label ranges (ArterialAtlas.nii from PVSMapping toolbox):
# ACA = 1..4   (ACAL, ACAR, MLSL, MLSR)
# MCA = 5..16  (LLS L/R + MCAF/P/T/O/I L/R)
# PCA = 17..24 (PCAT/PCAO/PCTP/ACTP L/R)
# VB  = 25..30 / LV = 31..32 (excluded from analyses)
ATLAS_L1_RANGES = {"ACA": (1, 4), "MCA": (5, 16), "PCA": (17, 24)}

PVSMAPPING_SH = Path(__file__).parent / "run_pvsmapping.sh"


def discover_sessions_completed(derivatives_dir: Path) -> List[Tuple[Path, str]]:
    """Return sorted (subject_path, session_id) tuples for fully preprocessed sessions.

    A session is considered complete only when BOTH of the following exist:

    * ``idio/5_DTIFIT/`` directory
    * ``freesurfer/recon/scripts/recon-all.done`` file

    Parameters
    ----------
    derivatives_dir:
        Root of the glym derivatives tree (e.g. ``<bids>/derivatives/glym``).
        Expected layout: ``sub-*/ses-*/{idio,freesurfer}/…``

    Returns
    -------
    List of ``(subject_path, session_id)`` tuples where *subject_path* is the
    full path to the subject directory under *derivatives_dir* (e.g.
    ``derivatives/glym/sub-S001``) and *session_id* is the session folder name
    (e.g. ``"ses-baseline"``).  The list is sorted alphabetically by subject
    then session.  Returns ``[]`` when *derivatives_dir* does not exist or
    contains no completed sessions.  Incomplete sessions are silently filtered
    out; no exception is raised.
    """
    if not derivatives_dir.exists():
        return []

    result: List[Tuple[Path, str]] = []

    subject_dirs = sorted(
        p for p in derivatives_dir.glob("sub-*") if p.is_dir()
    )

    for subject_path in subject_dirs:
        session_dirs = sorted(
            p for p in subject_path.glob("ses-*") if p.is_dir()
        )

        for session_path in session_dirs:
            idio_done = (session_path / "idio" / "5_DTIFIT").is_dir()
            fs_done = (
                session_path / "freesurfer" / "recon" / "scripts" / "recon-all.done"
            ).is_file()

            if idio_done and fs_done:
                result.append((subject_path, session_path.name))

    return result


def find_stroke_mask(subject_id: str, stroke_mask_dir: Path) -> Optional[Path]:
    """Return the stroke mask path for *subject_id*, or ``None`` if absent.

    The mask filename is derived by stripping the ``sub-`` prefix from
    *subject_id* and appending ``s.nii.gz``.  For example, ``"sub-S001"``
    maps to ``stroke_mask_dir/S001s.nii.gz``.

    Parameters
    ----------
    subject_id:
        BIDS subject identifier including the ``sub-`` prefix
        (e.g. ``"sub-S001"``).
    stroke_mask_dir:
        Directory containing stroke mask NIfTI files
        (e.g. ``/path/to/study/stroke_mask``).

    Returns
    -------
    ``Path`` to the mask file when it exists, otherwise ``None``.
    Returns ``None`` (rather than raising) when *stroke_mask_dir* does not
    exist.

    Raises
    ------
    ValueError
        If *subject_id* does not start with ``"sub-"``.
    """
    if not subject_id.startswith("sub-"):
        raise ValueError(
            f"subject_id must start with 'sub-', got {subject_id!r}"
        )

    if not stroke_mask_dir.exists():
        return None

    # Strip the "sub-" prefix, append "s.nii.gz"
    bare_id = subject_id[len("sub-"):]
    mask_path = stroke_mask_dir / f"{bare_id}s.nii.gz"

    return mask_path if mask_path.exists() else None


def reslice_lesion_to_t1(lesion_mask: Path, t1_ref: Path, out_path: Path) -> Path:
    """Resample a stroke lesion NIfTI onto the T1 reference grid.

    The lesion mask is already in T1 world space but typically lives on a
    different sampling grid (e.g. 384×384×23 at 0.573×0.573×7 mm vs the T1 at
    256×256×176 at 1 mm iso).  Nearest-neighbour interpolation (``order=0``)
    is used to preserve binary semantics.

    The output is cast to ``uint8`` before saving so the file remains a proper
    binary mask.

    Parameters
    ----------
    lesion_mask:
        Path to the source lesion NIfTI (any grid, same world space as T1).
    t1_ref:
        Path to the T1 reference NIfTI whose grid defines the target shape and
        affine.
    out_path:
        Desired output path (parent directories are created if absent).

    Returns
    -------
    *out_path* — the path to the saved resampled mask.
    """
    lesion_img = nib.load(str(lesion_mask))
    t1_img = nib.load(str(t1_ref))
    resampled = resample_from_to(lesion_img, t1_img, order=0)

    # Cast to uint8 to preserve binary mask semantics
    resampled_data = resampled.get_fdata().astype(np.uint8)
    out_img = nib.Nifti1Image(resampled_data, t1_img.affine, t1_img.header)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(out_img, str(out_path))
    return out_path


def _resample_to_grid(src: Path, ref: Path, out: Path, order: int = 0) -> Path:
    """Resample a NIfTI onto another image's grid via nibabel.

    `order=0` for binary/label masks, `order=3` for continuous intensities.
    The FreeSurfer-conformed brain.mgz (256³) needs this to match the
    BIDS-native T1w grid (e.g. 256×256×176) before being combined with
    lesion masks or BIDS-grid downstream outputs.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    src_img = nib.load(str(src))
    ref_img = nib.load(str(ref))
    resampled = resample_from_to(src_img, ref_img, order=order)
    nib.save(resampled, str(out))
    return out


def build_lesion_excluded_wm_mask(
    freesurfer_dir: Path,
    lesion_t1_path: Optional[Path],
    out_dir: Path,
    threads: int = 1,
    t1_ref: Optional[Path] = None,
) -> Path:
    """Build a WM mask with the stroke lesion region excluded.

    Calls :func:`glym.pvs.segment.create_wm_mask_for_pvs` to obtain the
    standard cerebellum-excluded WM mask, then optionally subtracts the
    lesion voxels.

    Blank lesion masks (all-zero files) are treated as equivalent to
    ``lesion_t1_path=None`` — this is intentional because subjects
    S005/S010/S017/S029 have placeholder stroke mask files that contain no
    non-zero voxels.  Treating them as a no-op avoids writing an unnecessary
    extra file and keeps downstream handling uniform.

    Parameters
    ----------
    freesurfer_dir:
        Path to the FreeSurfer recon-all output directory.
    lesion_t1_path:
        Path to the lesion mask already resampled onto the T1 grid (see
        :func:`reslice_lesion_to_t1`), or ``None`` if no stroke mask exists
        for this subject.
    out_dir:
        Directory that receives the WM mask (and, when a lesion is present,
        the subtracted mask ``WM_mask_lesion_excluded.nii.gz``).
    threads:
        Thread count forwarded to ``create_wm_mask_for_pvs``.

    Returns
    -------
    Path to the final WM mask: either the standard
    ``WM_mask_no_cerebellum.nii.gz`` (when no lesion or blank lesion) or the
    new ``WM_mask_lesion_excluded.nii.gz``.
    """
    wm_mask_path = create_wm_mask_for_pvs(
        freesurfer_dir, out_dir, exclude_cerebellum_flag=True, threads=threads
    )

    # Optionally resample WM mask onto the BIDS T1 grid. FreeSurfer outputs
    # are in conformed 256³ space; downstream consumers (lesion masks, FLIRT
    # outputs) live on the BIDS T1 grid. Resampling here keeps shapes aligned.
    if t1_ref is not None:
        wm_mask_path = _resample_to_grid(
            wm_mask_path, t1_ref, out_dir / "WM_mask_no_cerebellum_T1grid.nii.gz", order=0
        )

    # No lesion supplied — return the standard WM mask unchanged.
    if lesion_t1_path is None:
        return wm_mask_path

    lesion_img = nib.load(str(lesion_t1_path))
    lesion_data = lesion_img.get_fdata()

    # Blank mask (all zeros) — treat as no lesion.
    if not np.any(lesion_data):
        return wm_mask_path

    wm_img = nib.load(str(wm_mask_path))
    wm_data = wm_img.get_fdata()

    wm_excluded = (wm_data.astype(bool) & ~lesion_data.astype(bool)).astype(np.uint8)

    excluded_path = out_dir / "WM_mask_lesion_excluded.nii.gz"
    nib.save(nib.Nifti1Image(wm_excluded, wm_img.affine, wm_img.header), str(excluded_path))
    return excluded_path


def warp_lesion_to_dwi(
    lesion_t1: Path,
    str2epi_mat: Path,
    dwi_ref: Path,
    out_path: Path,
) -> Path:
    """Warp a T1-space binary lesion mask into DWI space using FSL FLIRT.

    Applies a pre-computed FLIRT transformation matrix (T1 → DWI) with
    nearest-neighbour interpolation to preserve binary mask semantics.

    Parameters
    ----------
    lesion_t1:
        Path to the lesion mask in T1 space (binary NIfTI).
    str2epi_mat:
        Path to the FSL FLIRT 4×4 affine matrix (``str2epi.mat``) produced by
        iDIO step 4 (``idio/4_T1preproc/Reg_matrix/str2epi.mat``).
    dwi_ref:
        Path to the DWI reference image that defines the target grid (e.g.
        ``idio/Preprocessed_data/dwi_preprocessed-Average_b0.nii.gz``).
    out_path:
        Desired output path for the warped lesion mask.  Parent directories are
        created automatically.

    Returns
    -------
    *out_path* — the path to the saved warped mask.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = (
        f"flirt -in {lesion_t1} -ref {dwi_ref} -applyxfm -init {str2epi_mat} "
        f"-interp nearestneighbour -out {out_path}"
    )
    run_command(cmd)
    return out_path


def build_lesion_excluded_brain_mask_dwi(
    t1w_mask_in_dwi: Path,
    lesion_dwi: Optional[Path],
    out_path: Path,
) -> Path:
    """Build a brain mask in DWI space with the stroke lesion region excluded.

    Takes the existing ``T1w_mask_inDWIspace.nii.gz`` produced by iDIO and
    optionally subtracts lesion voxels that have already been warped into DWI
    space (see :func:`warp_lesion_to_dwi`).

    Blank lesion masks (all-zero files) are treated as equivalent to
    ``lesion_dwi=None`` — a no-op that returns the original brain mask path
    unchanged.  This mirrors the behaviour of
    :func:`build_lesion_excluded_wm_mask` for consistency.

    Parameters
    ----------
    t1w_mask_in_dwi:
        Path to the T1 brain mask already in DWI space
        (``idio/Preprocessed_data/T1w_mask_inDWIspace.nii.gz``).
    lesion_dwi:
        Path to the lesion mask warped into DWI space (see
        :func:`warp_lesion_to_dwi`), or ``None`` when no stroke mask is
        available for this subject.
    out_path:
        Desired output path for the lesion-excluded brain mask.

    Returns
    -------
    When no lesion is provided (or the lesion is blank): *t1w_mask_in_dwi*
    unchanged.  Otherwise: *out_path*, the newly written lesion-excluded mask.
    """
    # No lesion supplied — return the existing brain mask unchanged.
    if lesion_dwi is None:
        return t1w_mask_in_dwi

    lesion_img = nib.load(str(lesion_dwi))
    lesion_data = lesion_img.get_fdata()

    # Blank mask (all zeros) — treat as no lesion.
    if not np.any(lesion_data):
        return t1w_mask_in_dwi

    brain_img = nib.load(str(t1w_mask_in_dwi))
    brain_data = brain_img.get_fdata()

    excluded = (brain_data.astype(bool) & ~lesion_data.astype(bool)).astype(np.uint8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(excluded, brain_img.affine, brain_img.header), str(out_path))
    return out_path


def run_pvs_with_custom_mask(
    brain_mgz: Path,
    wm_mask: Path,
    out_dir: Path,
    threshold: float,
    threads: int = 1,
    t1_ref: Optional[Path] = None,
) -> Path:
    """Run the PVS mapping pipeline with a caller-supplied WM mask.

    Forks :func:`glym.analyze_t1.run_pvs_mapping` so that callers can inject a
    lesion-excluded (or otherwise customised) white-matter mask instead of
    letting the pipeline generate one via ``create_wm_mask_for_pvs``.

    Pipeline steps:

    1. ``mrconvert brain.mgz → Staged_Outputs/T1w.nii.gz``
    2. ANLM denoise ``T1w.nii.gz → T1w_denoised.nii.gz``
    3. Frangi tubularity filter ``T1w_denoised.nii.gz → FrangiTube.nii.gz``
    4. **Skip** ``create_wm_mask_for_pvs`` — use the supplied *wm_mask* instead
    5. ``fslmaths FrangiTube -mul wm_mask FrangiTube_masked.nii.gz``
    6. Threshold ``FrangiTube_masked → PVS_Mapping.nii.gz``

    Parameters
    ----------
    brain_mgz:
        Path to FreeSurfer's ``brain.mgz`` (typically
        ``freesurfer/recon/mri/brain.mgz``).
    wm_mask:
        Path to the white-matter mask to apply (e.g. a lesion-excluded mask
        produced by :func:`build_lesion_excluded_wm_mask`).
    out_dir:
        Root output directory.  Intermediate files land in
        ``out_dir/Staged_Outputs/``; the final PVS map is written to
        ``out_dir/PVS_Mapping.nii.gz``.
    threshold:
        Tubularity intensity threshold forwarded to
        :func:`glym.pvs.threshold.apply_threshold`.
    threads:
        Thread count forwarded to :func:`glym.analyze_t1.run_frangi_filter`.

    Returns
    -------
    Path to ``out_dir/PVS_Mapping.nii.gz``.
    """
    out_dir = Path(out_dir)
    staged = out_dir / "Staged_Outputs"
    staged.mkdir(parents=True, exist_ok=True)

    t1_nii = staged / "T1w.nii.gz"
    run_command(f"mrconvert {brain_mgz} {t1_nii} -force")

    # When t1_ref is given, resample brain.mgz onto the BIDS T1 grid so PVS
    # outputs match the supplied WM mask + downstream BIDS-grid maps.
    if t1_ref is not None:
        t1_nii = _resample_to_grid(t1_nii, t1_ref, staged / "T1w_T1grid.nii.gz", order=3)

    t1_denoised = staged / "T1w_denoised.nii.gz"
    anlm_denoise(t1_nii, t1_denoised)

    frangi = staged / "FrangiTube.nii.gz"
    run_frangi_filter(t1_denoised, frangi, threads)

    frangi_masked = staged / "FrangiTube_masked.nii.gz"
    run_command(f"fslmaths {frangi} -mul {wm_mask} {frangi_masked}")

    pvs_out = out_dir / "PVS_Mapping.nii.gz"
    apply_threshold(
        input_file=frangi_masked,
        output_file=pvs_out,
        threshold=threshold,
        mask_file=wm_mask,
    )
    return pvs_out


def warp_atlas_to_t1(
    atlas_mni: Path,
    fa2template_affine: Path,
    fa2template_inverse_warp: Path,
    epi2str_mat: Path,
    dwi_ref: Path,
    t1_ref: Path,
    out_dir: Path,
) -> Path:
    """Warp the arterial atlas from MNI space to T1 subject space.

    Two-step warp:

    1. **MNI → DWI** via ANTs inverse transform chain: applies the inverse
       affine (``[affine,1]``) followed by the inverse deformation field, using
       the ANTs convention that transforms are applied in *reverse* listed
       order.  Nearest-neighbour interpolation preserves integer label values.

    2. **DWI → T1** via FSL FLIRT with the pre-computed ``epi2str.mat``
       registration matrix produced by iDIO step 4.  Again nearest-neighbour
       interpolation.

    Parameters
    ----------
    atlas_mni:
        Path to the source atlas NIfTI in MNI152 1 mm space
        (e.g. ``ArterialAtlas_level2.nii``).
    fa2template_affine:
        Path to the ANTs affine matrix ``fa2template_0GenericAffine.mat``.
    fa2template_inverse_warp:
        Path to the ANTs inverse deformation field
        ``fa2template_1InverseWarp.nii.gz``.
    epi2str_mat:
        Path to the FSL FLIRT matrix ``epi2str.mat``
        (``idio/4_T1preproc/Reg_matrix/epi2str.mat``).
    dwi_ref:
        Path to the DWI reference image
        (``idio/Preprocessed_data/dwi_preprocessed-Average_b0.nii.gz``).
    t1_ref:
        Path to the T1 reference image
        (``idio/Preprocessed_data/T1w_preprocessed.nii.gz``).
    out_dir:
        Output directory.  Created (including parents) if absent.

    Returns
    -------
    Path to ``out_dir/atlas_T1.nii.gz`` — the atlas in T1 subject space.
    Intermediate file ``out_dir/atlas_DWI.nii.gz`` is also written.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    atlas_dwi = out_dir / "atlas_DWI.nii.gz"
    # shlex.quote each path — the upstream atlas dir name contains a space
    # ("Diffusion Toolbox") which the shell would otherwise split on.
    import shlex
    q = lambda p: shlex.quote(str(p))
    cmd_ants = (
        f"antsApplyTransforms -d 3 -i {q(atlas_mni)} -r {q(dwi_ref)} "
        f"-t [{fa2template_affine},1] -t {q(fa2template_inverse_warp)} "
        f"-n NearestNeighbor -o {q(atlas_dwi)}"
    )
    run_command(cmd_ants)

    atlas_t1 = out_dir / "atlas_T1.nii.gz"
    cmd_flirt = (
        f"flirt -in {q(atlas_dwi)} -ref {q(t1_ref)} -applyxfm -init {q(epi2str_mat)} "
        f"-interp nearestneighbour -out {q(atlas_t1)}"
    )
    run_command(cmd_flirt)
    return atlas_t1


def warp_fwe_to_t1(fwe_map: Path, epi2str_mat: Path, t1_ref: Path, out_path: Path) -> Path:
    """Warp a DWI-space FWE continuous map into T1 subject space using FSL FLIRT.

    Applies a pre-computed FLIRT transformation matrix (DWI → T1) with
    trilinear interpolation to preserve the continuous value range of free-water
    fraction maps (FW_F, FW_AD, FW_MD).

    Parameters
    ----------
    fwe_map:
        Path to the FWE output NIfTI in DWI space (e.g. ``FW_F.nii.gz``).
    epi2str_mat:
        Path to the FSL FLIRT 4×4 affine matrix ``epi2str.mat`` produced by
        iDIO step 4 (``idio/4_T1preproc/Reg_matrix/epi2str.mat``).
    t1_ref:
        Path to the T1 reference image that defines the target grid (e.g.
        ``idio/Preprocessed_data/T1w_preprocessed.nii.gz``).
    out_path:
        Desired output path for the warped map.  Parent directories are
        created automatically.

    Returns
    -------
    *out_path* — the path to the saved warped FWE map.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = (
        f"flirt -in {fwe_map} -ref {t1_ref} -applyxfm -init {epi2str_mat} "
        f"-interp trilinear -out {out_path}"
    )
    run_command(cmd)
    return out_path


def parse_tiv(aseg_stats_path: Path) -> float:
    """Parse the Estimated Total Intracranial Volume from a FreeSurfer aseg.stats file.

    FreeSurfer writes a line of the form::

        # Measure EstimatedTotalIntraCranialVol, eTIV, Estimated Total
        Intracranial Volume, 1547231.456789, mm^3

    The value (4th comma-separated field, index 3) is returned as a ``float``
    in mm³.

    Parameters
    ----------
    aseg_stats_path:
        Path to FreeSurfer's ``aseg.stats`` file (typically
        ``freesurfer/recon/stats/aseg.stats``).

    Returns
    -------
    TIV in mm³ as a ``float``.

    Raises
    ------
    FileNotFoundError
        If *aseg_stats_path* does not exist.
    ValueError
        If the ``EstimatedTotalIntraCranialVol`` line is absent, or if the
        4th field cannot be parsed as a float.
    """
    if not aseg_stats_path.exists():
        raise FileNotFoundError(f"aseg.stats not found: {aseg_stats_path}")
    with open(aseg_stats_path) as f:
        for line in f:
            if line.startswith("# Measure EstimatedTotalIntraCranialVol"):
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 4:
                    raise ValueError(f"Could not parse TIV value: {line.strip()}")
                try:
                    return float(parts[3])
                except ValueError as e:
                    raise ValueError(f"Could not parse TIV value: {line.strip()}") from e
    raise ValueError(f"EstimatedTotalIntraCranialVol not found in {aseg_stats_path}")


def split_territories(atlas_t1: Path, out_dir: Path) -> dict:
    """Extract binary territory masks from a T1-space arterial atlas.

    Labels used (from :data:`ATLAS_LABELS`):

    * ACA = 1
    * MCA = 3
    * PCA = 5

    All other labels (e.g. 0, 7, 9) are excluded from the output masks.

    Parameters
    ----------
    atlas_t1:
        Path to the warped atlas NIfTI in T1 subject space (integer labels).
    out_dir:
        Output directory.  Created (including parents) if absent.

    Returns
    -------
    ``dict`` with keys ``"ACA"``, ``"MCA"``, ``"PCA"`` mapping to
    ``Path`` objects for the corresponding binary ``uint8`` mask files
    (``ACA_T1.nii.gz``, ``MCA_T1.nii.gz``, ``PCA_T1.nii.gz``).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    atlas_img = nib.load(str(atlas_t1))
    atlas_data = atlas_img.get_fdata().astype(int)
    result = {}
    for name, label in ATLAS_LABELS.items():
        mask = (atlas_data == label).astype(np.uint8)
        out_path = out_dir / f"{name}_T1.nii.gz"
        nib.save(nib.Nifti1Image(mask, atlas_img.affine), str(out_path))
        result[name] = out_path
    return result


# ---------------------------------------------------------------------------
# PVSMapping.sh integration (Task A4-bis, replaces the QIT-direct PVS path)
# ---------------------------------------------------------------------------


def run_pvs_via_pvsmapping_sh(
    recon_dir: Path,
    out_dir: Path,
    threshold: Optional[float] = 2.3,
    threads: int = 1,
) -> dict:
    """Run the canonical PVSMapping pipeline (scripts/run_pvsmapping.sh).

    This invokes the standalone PVSMapping pipeline (preprocessing, WM/Sub
    segmentation with ventricle exclusion, ANTs SyN atlas warp T1↔Atlas,
    QIT Frangi, Frangi_threshold.m normalisation + connected-component
    filter ≥5 voxels). Recon-all is NOT re-run; the existing FreeSurfer
    recon directory is symlinked in.

    All outputs land in FreeSurfer-conformed T1 space (brain.mgz grid).

    Parameters
    ----------
    recon_dir:
        Existing FreeSurfer recon-all output directory.
    out_dir:
        Directory for PVS outputs. Created if absent.
    threshold:
        Frangi threshold (after Frangi_threshold.m's IQR normalisation).
        ``None`` triggers IQR-based default.
    threads:
        Threads forwarded to mrtrix + ANTs + QIT.

    Returns
    -------
    dict with keys ``pvs_map``, ``atlas_t1``, ``wm_area`` (all Paths).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    import shlex
    q = lambda p: shlex.quote(str(p))
    cmd = (
        f"bash {q(PVSMAPPING_SH)} -recon {q(recon_dir)} -o {q(out_dir)} "
        f"-threads {int(threads)}"
    )
    if threshold is not None:
        cmd += f" -thr {float(threshold)}"
    run_command(cmd)

    return {
        "pvs_map": out_dir / "PVS_Mapping.nii.gz",
        "atlas_t1": out_dir / "Staged_Outputs" / "T1Atlas_Warped.nii.gz",
        "wm_area": out_dir / "Staged_Outputs" / "WM_area.nii.gz",
    }


def split_territories_l1(atlas_t1: Path, out_dir: Path) -> dict:
    """Split a Level-1 ArterialAtlas into ACA/MCA/PCA bilateral masks.

    Label ranges are inclusive on both ends — see :data:`ATLAS_L1_RANGES`.
    Outputs binary uint8 masks named ``{ACA,MCA,PCA}_T1.nii.gz``.

    Parameters
    ----------
    atlas_t1:
        Path to T1Atlas_Warped.nii.gz (PVSMapping.sh output, Level-1 labels).
    out_dir:
        Where the per-territory masks land.

    Returns
    -------
    ``dict`` with keys ``ACA``/``MCA``/``PCA`` mapping to Paths.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    atlas_img = nib.load(str(atlas_t1))
    atlas_data = np.rint(atlas_img.get_fdata()).astype(int)  # NN warp may leave float labels
    result = {}
    for name, (lo, hi) in ATLAS_L1_RANGES.items():
        mask = ((atlas_data >= lo) & (atlas_data <= hi)).astype(np.uint8)
        out_path = out_dir / f"{name}_T1.nii.gz"
        nib.save(nib.Nifti1Image(mask, atlas_img.affine), str(out_path))
        result[name] = out_path
    return result


# FreeSurfer aseg labels treated as ventricle/CSF/choroid (excluded from PVS).
# 4=Left-Lateral-Ventricle, 5=Left-Inf-Lat-Vent, 14=3rd-Vent, 15=4th-Vent,
# 24=CSF, 31=Left-choroid-plexus, 43=Right-Lateral-Vent, 44=Right-Inf-Lat-Vent,
# 63=Right-choroid-plexus.
VENTRICLE_CSF_LABELS: Tuple[int, ...] = (4, 5, 14, 15, 24, 31, 43, 44, 63)

#: FreeSurfer aseg labels for infratentorial structures excluded from
#: whole-brain tissue masks: brainstem (16), cerebellum WM L/R (7/46),
#: cerebellum cortex L/R (8/47). Standard 'cerebrum-only' exclusion.
INFRATENTORIAL_ASEG_LABELS: Tuple[int, ...] = (16, 7, 46, 8, 47)


def build_ventricle_mask_t1(
    freesurfer_dir: Path,
    t1_ref: Path,
    out_path: Path,
    labels: Iterable[int] = VENTRICLE_CSF_LABELS,
    dilate: int = 1,
) -> Path:
    """Build a binary ventricle/CSF/choroid mask on the T1 reference grid.

    PVSMapping.sh's WM_area still bleeds ~60-130 ventricle voxels per session
    because of 5tt partial volume at the ventricle wall. We rebuild a strict
    aseg-derived mask (lateral/3rd/4th ventricles, CSF, bilateral choroid
    plexus), dilate by *dilate* voxels to catch the partial-volume border,
    then resample to the T1 grid via nearest neighbour.

    Parameters
    ----------
    freesurfer_dir:
        FreeSurfer recon directory (must contain ``mri/aseg.mgz``).
    t1_ref:
        Reference NIfTI whose grid defines the output shape and affine.
    out_path:
        Destination for the uint8 binary mask.
    labels:
        Aseg label set to binarise.
    dilate:
        Binary-dilation iterations applied on the aseg grid before resampling.
        Set to 0 to disable.
    """
    from scipy.ndimage import binary_dilation

    aseg_path = Path(freesurfer_dir) / "mri" / "aseg.mgz"
    aseg_img = nib.load(str(aseg_path))
    aseg_data = np.rint(aseg_img.get_fdata()).astype(np.int32)

    mask = np.zeros_like(aseg_data, dtype=bool)
    for lab in labels:
        mask |= aseg_data == lab

    if dilate > 0:
        mask = binary_dilation(mask, iterations=int(dilate))

    mask_img = nib.Nifti1Image(mask.astype(np.uint8), aseg_img.affine)
    t1_img = nib.load(str(t1_ref))
    resampled = resample_from_to(mask_img, t1_img, order=0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_img = nib.Nifti1Image(
        resampled.get_fdata().astype(np.uint8),
        t1_img.affine,
        t1_img.header,
    )
    nib.save(out_img, str(out_path))
    return out_path


def build_wholebrain_tissue_masks_T1grid(
    staged_outputs_dir: Path,
    fw_f_t1_path: Path,
    masks_dir: Path,
    lesion_t1_path: Optional[Path] = None,
) -> Dict[str, np.ndarray]:
    """Build three whole-brain tissue masks on the T1 grid.

    Reads ``5tt.nii.gz`` and ``aseg.nii.gz`` from *staged_outputs_dir* (both
    on the FreeSurfer conformed 256³ grid), thresholds the 5tt channels at
    0.5 to obtain:

    - ``WB_WM`` = 5tt channel 2 (WM)
    - ``WB_GM`` = 5tt channel 0 ∪ channel 1 (cortical + subcortical GM)
    - ``WB_WMGM`` = ``WB_WM`` ∪ ``WB_GM``

    Subtracts voxels with ``aseg ∈ INFRATENTORIAL_ASEG_LABELS`` (brainstem +
    bilateral cerebellum). Resamples each mask onto the T1 grid defined by
    *fw_f_t1_path* via ``_resample_to_grid(..., order=0)``. When *lesion_t1_path*
    is provided and the file exists, subtracts the lesion voxels from each
    resampled mask. Writes the three masks as
    ``WB_{WM,GM,WMGM}_T1grid.nii.gz`` under *masks_dir*.

    Parameters
    ----------
    staged_outputs_dir:
        Directory containing ``5tt.nii.gz`` and ``aseg.nii.gz``
        (typically ``pvs/Staged_Outputs/`` for the session).
    fw_f_t1_path:
        Path to ``fwe/FW_F_T1.nii.gz``; used only for its grid/affine
        as the resample target.
    masks_dir:
        Output directory for the three ``WB_*_T1grid.nii.gz`` mask NIfTIs.
        Created if missing.
    lesion_t1_path:
        Optional stroke mask on the T1 grid. When provided, voxels where the
        lesion is non-zero are subtracted from every output mask.

    Returns
    -------
    dict
        Mapping ``{"WB_WM": ndarray[bool], "WB_GM": ndarray[bool],
        "WB_WMGM": ndarray[bool]}``. Each array is on the T1 grid.
    """
    masks_dir.mkdir(parents=True, exist_ok=True)
    staged_outputs_dir = Path(staged_outputs_dir)

    # ---- load 5tt and aseg on conformed grid ----
    tt_img = nib.load(str(staged_outputs_dir / "5tt.nii.gz"))
    tt = tt_img.get_fdata()
    aseg_img = nib.load(str(staged_outputs_dir / "aseg.nii.gz"))
    aseg = np.rint(aseg_img.get_fdata()).astype(np.int32)

    # ---- threshold 5tt channels at 0.5 ----
    wm_raw = tt[..., 2] > 0.5
    gm_raw = (tt[..., 0] > 0.5) | (tt[..., 1] > 0.5)
    wmgm_raw = wm_raw | gm_raw

    # ---- subtract infratentorial structures (conformed grid) ----
    excl = np.zeros_like(aseg, dtype=bool)
    for lab in INFRATENTORIAL_ASEG_LABELS:
        excl |= aseg == lab
    wm_clean = wm_raw & ~excl
    gm_clean = gm_raw & ~excl
    wmgm_clean = wmgm_raw & ~excl

    # ---- write cleaned masks (conformed grid) to disk, then resample to T1 ----
    affine = aseg_img.affine
    out_paths = {}
    for name, arr in (("WB_WM", wm_clean), ("WB_GM", gm_clean), ("WB_WMGM", wmgm_clean)):
        src = masks_dir / f"_{name}_conformed.nii.gz"
        nib.save(nib.Nifti1Image(arr.astype(np.uint8), affine), str(src))
        dst = masks_dir / f"{name}_T1grid.nii.gz"
        _resample_to_grid(src, fw_f_t1_path, dst, order=0)
        src.unlink()  # drop intermediate
        out_paths[name] = dst

    # ---- load resampled masks, optionally subtract lesion ----
    lesion_arr = None
    if lesion_t1_path is not None and Path(lesion_t1_path).exists():
        lesion_arr = nib.load(str(lesion_t1_path)).get_fdata() > 0
        # Defensive shape check — the resampled WB_WM lives on the same T1 grid
        # as fw_f_t1_path; the lesion must too. A mismatch indicates a caller bug.
        expected_shape = nib.load(str(fw_f_t1_path)).shape
        if lesion_arr.shape != expected_shape:
            raise ValueError(
                f"Lesion shape {lesion_arr.shape} does not match T1 grid "
                f"{expected_shape} for {lesion_t1_path}"
            )

    results: Dict[str, np.ndarray] = {}
    for name, path in out_paths.items():
        img = nib.load(str(path))
        m = img.get_fdata() > 0.5
        if lesion_arr is not None:
            m = m & ~lesion_arr
            # Persist the lesion-subtracted version (overwrite the file)
            nib.save(nib.Nifti1Image(m.astype(np.uint8), img.affine), str(path))
        results[name] = m
    return results


def apply_exclusion_masks(
    input_mask: Path,
    exclusion_masks: List[Optional[Path]],
    out_path: Path,
) -> Path:
    """Subtract the union of *exclusion_masks* from *input_mask*, save as uint8.

    Used to remove ventricle/CSF (and optionally a stroke lesion) from
    PVS_Mapping_T1grid or WM_area_T1grid before stats. ``None`` entries in
    *exclusion_masks* are ignored, so callers can pass an optional lesion path
    directly. All masks must share the same shape as *input_mask*.

    With no non-None exclusions, the input is still re-saved as uint8 at
    *out_path* so downstream code always sees a consistent file.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    input_img = nib.load(str(input_mask))
    input_data = input_img.get_fdata().astype(bool)

    excl = np.zeros_like(input_data, dtype=bool)
    for m in exclusion_masks:
        if m is None:
            continue
        ed = nib.load(str(m)).get_fdata().astype(bool)
        if ed.shape != input_data.shape:
            raise ValueError(
                f"Shape mismatch in apply_exclusion_masks: input={input_data.shape}, "
                f"exclusion={ed.shape} from {m}"
            )
        excl |= ed

    cleaned = (input_data & ~excl).astype(np.uint8)
    nib.save(nib.Nifti1Image(cleaned, input_img.affine, input_img.header), str(out_path))
    return out_path


# ---------------------------------------------------------------------------
# Stats computation — Task A8
# ---------------------------------------------------------------------------

#: Ordered column names for the 31-column per-session Excel row.
STATS_COLUMNS = [
    "subject_id",
    "session_id",
    "has_stroke_mask",
    "WM_PVS_voxels",
    "WM_PVS_pct_TIV",
    "WM_mean_F",
    "WM_mean_AD",
    "WM_mean_MD",
    "ALPS_L",
    "ALPS_R",
    "ACA_PVS_voxels",
    "ACA_PVS_pct_terr",
    "ACA_mean_F",
    "ACA_mean_AD",
    "ACA_mean_MD",
    "MCA_PVS_voxels",
    "MCA_PVS_pct_terr",
    "MCA_mean_F",
    "MCA_mean_AD",
    "MCA_mean_MD",
    "PCA_PVS_voxels",
    "PCA_PVS_pct_terr",
    "PCA_mean_F",
    "PCA_mean_AD",
    "PCA_mean_MD",
    "WB_WM_voxels",
    "WB_WM_mean_F",
    "WB_GM_voxels",
    "WB_GM_mean_F",
    "WB_WMGM_voxels",
    "WB_WMGM_mean_F",
]

#: Per-column descriptions written to the "definitions" sheet/CSV.
#: Notation: PVS_mask = ventricle+CSF+choroid (dilated 1 voxel) and lesion (when
#: present) are subtracted from the canonical PVSMapping.sh output before stats.
COLUMN_DEFINITIONS: List[Tuple[str, str]] = [
    ("subject_id", "BIDS subject identifier (e.g. sub-S001)."),
    ("session_id", "BIDS session identifier: ses-baseline or ses-90d."),
    ("has_stroke_mask",
        "True when a non-blank stroke lesion mask exists for this subject "
        "(applied to both baseline and 90d sessions)."),
    ("WM_PVS_voxels",
        "Count of perivascular-space voxels in white matter on the T1 native "
        "grid (1 mm³ isotropic, so voxel count == mm³). Excludes cerebellum, "
        "ventricles + CSF + choroid plexus (FreeSurfer aseg labels 4/5/14/15/24/"
        "31/43/44/63, dilated 1 voxel) and the stroke lesion when present."),
    ("WM_PVS_pct_TIV",
        "WM_PVS_voxels / TIV × 100 (units: %). TIV is FreeSurfer aseg.stats "
        "EstimatedTotalIntraCranialVol in mm³. Already × 100 — 0.13 means 0.13 %."),
    ("WM_mean_F",
        "Mean free-water fraction (DIPY FreeWaterTensorModel) averaged over "
        "voxels where PVS_mask = 1. Range [0, 1]; higher = more free water."),
    ("WM_mean_AD",
        "Mean axial diffusivity (largest tensor eigenvalue) of the free-water-"
        "corrected tensor, averaged over PVS_mask. Units: mm²/s."),
    ("WM_mean_MD",
        "Mean mean-diffusivity ((λ1+λ2+λ3)/3) of the free-water-corrected "
        "tensor, averaged over PVS_mask. Units: mm²/s."),
    ("ALPS_L",
        "Left-hemisphere DTI-ALPS index (Diffusion-along-Perivascular-Spaces; "
        "Taoka et al.). Computed by iDIO/ALPS at fixed JHU-template ROIs; "
        "lesion masking is not applied to ALPS ROIs."),
    ("ALPS_R", "Right-hemisphere DTI-ALPS index. Same caveat as ALPS_L."),
    ("ACA_PVS_voxels",
        "PVS voxels within the bilateral ACA territory (ArterialAtlas Level-1 "
        "labels 1-4: ACAL/ACAR/MLSL/MLSR)."),
    ("ACA_PVS_pct_terr",
        "ACA_PVS_voxels / (WM ∩ ACA ∩ ~lesion ∩ ~ventricle) × 100. "
        "Denominator is the white-matter volume within the ACA territory."),
    ("ACA_mean_F", "Mean free-water fraction within PVS_mask ∩ ACA territory."),
    ("ACA_mean_AD", "Mean axial diffusivity within PVS_mask ∩ ACA (mm²/s)."),
    ("ACA_mean_MD", "Mean mean-diffusivity within PVS_mask ∩ ACA (mm²/s)."),
    ("MCA_PVS_voxels",
        "PVS voxels within the bilateral MCA territory (Level-1 labels 5-16: "
        "LLS L/R and MCAF/MCAP/MCAT/MCAO/MCAI L/R)."),
    ("MCA_PVS_pct_terr",
        "MCA_PVS_voxels / (WM ∩ MCA ∩ ~lesion ∩ ~ventricle) × 100."),
    ("MCA_mean_F", "Mean free-water fraction within PVS_mask ∩ MCA territory."),
    ("MCA_mean_AD", "Mean axial diffusivity within PVS_mask ∩ MCA (mm²/s)."),
    ("MCA_mean_MD", "Mean mean-diffusivity within PVS_mask ∩ MCA (mm²/s)."),
    ("PCA_PVS_voxels",
        "PVS voxels within the bilateral PCA territory (Level-1 labels 17-24: "
        "PCAT/PCAO/PCTP/ACTP L/R)."),
    ("PCA_PVS_pct_terr",
        "PCA_PVS_voxels / (WM ∩ PCA ∩ ~lesion ∩ ~ventricle) × 100."),
    ("PCA_mean_F", "Mean free-water fraction within PVS_mask ∩ PCA territory."),
    ("PCA_mean_AD", "Mean axial diffusivity within PVS_mask ∩ PCA (mm²/s)."),
    ("PCA_mean_MD", "Mean mean-diffusivity within PVS_mask ∩ PCA (mm²/s)."),
    ("WB_WM_voxels",
        "Whole-brain cerebral WM voxel count on the T1 grid (1 mm³ iso → mm³). "
        "From 5tt channel 2 thresholded > 0.5, minus brainstem + cerebellum "
        "(FreeSurfer aseg 16/7/46/8/47), minus stroke lesion when present."),
    ("WB_WM_mean_F",
        "Mean DIPY free-water fraction inside the cleaned WB_WM mask. "
        "Range [0, 1]; higher = more free water."),
    ("WB_GM_voxels",
        "Whole-brain cerebral GM voxel count (mm³). From 5tt channel 0 ∪ "
        "channel 1 (cortical + subcortical GM) thresholded > 0.5, minus "
        "brainstem + cerebellum, minus stroke lesion when present."),
    ("WB_GM_mean_F",
        "Mean DIPY free-water fraction inside the cleaned WB_GM mask. "
        "Range [0, 1]; higher = more free water."),
    ("WB_WMGM_voxels",
        "Whole-brain cerebral WM ∪ GM voxel count (mm³). From 5tt channels 0–2 "
        "thresholded > 0.5, minus brainstem + cerebellum, minus stroke lesion when "
        "present. Note: 5tt tissue-type probabilities sum to 1 per voxel, so at "
        "most one of WM/cortical-GM/subcortical-GM exceeds 0.5 at any voxel — "
        "WB_WMGM_voxels equals WB_WM_voxels + WB_GM_voxels exactly in practice."),
    ("WB_WMGM_mean_F",
        "Mean DIPY free-water fraction inside the cleaned WB_WMGM mask. "
        "Range [0, 1]; higher = more free water."),
]


def _nan_safe_mean(data: np.ndarray, mask: np.ndarray) -> float:
    """Return the mean of *data* at positions where *mask* is True.

    Returns ``float("nan")`` when *mask* has no True elements.

    Parameters
    ----------
    data:
        Numeric array (any shape).
    mask:
        Boolean array of the same shape.

    Returns
    -------
    Mean as a Python ``float``, or ``nan`` if the mask selects no voxels.
    """
    if not mask.any():
        return float("nan")
    return float(data[mask].mean())


def _read_alps_csv(alps_csv: Path):
    """Parse ALPS_L and ALPS_R from the iDIO ALPS output CSV.

    Expected format::

        ALPS_L,ALPS_R
        1.23,1.45

    The first row with two parseable floats is used (header row is skipped
    because ``float("ALPS_L")`` will raise ``ValueError``).

    Parameters
    ----------
    alps_csv:
        Path to the ALPS CSV file.  May not exist.

    Returns
    -------
    ``(ALPS_L, ALPS_R)`` as floats, or ``(nan, nan)`` if the file is absent,
    empty, or malformed.
    """
    if not alps_csv.exists():
        return float("nan"), float("nan")
    try:
        with open(alps_csv) as f:
            rows = list(csv.reader(f))
        for row in rows:
            if len(row) >= 2:
                try:
                    return float(row[0]), float(row[1])
                except ValueError:
                    continue
        return float("nan"), float("nan")
    except Exception:
        return float("nan"), float("nan")


def compute_session_stats(
    subject_id: str,
    session_id: str,
    has_stroke_mask: bool,
    pvs_map_t1: Path,
    fw_f_t1: Path,
    fw_ad_t1: Path,
    fw_md_t1: Path,
    wm_mask_no_cereb: Path,
    lesion_t1: Optional[Path],
    territory_masks: dict,
    tiv_mm3: float,
    alps_csv: Path,
    staged_outputs_dir: Path,
    masks_dir: Path,
) -> dict:
    """Compute the 31-column per-session statistics row.

    All maps must be on the T1 native grid (1 mm iso → voxel volume = 1 mm³).
    The PVS map is assumed to have lesion voxels already excluded by upstream
    processing; only the territory denominator incorporates the lesion mask.

    Parameters
    ----------
    subject_id:
        BIDS subject identifier (e.g. ``"sub-S001"``).
    session_id:
        BIDS session identifier (e.g. ``"ses-baseline"``).
    has_stroke_mask:
        Whether a stroke mask was found for this subject.
    pvs_map_t1:
        Binary (0/1) PVS map in T1 native space.  Lesion voxels must already
        be excluded by the upstream PVS pipeline.
    fw_f_t1:
        Free-water fraction map (continuous) warped to T1 native space.
    fw_ad_t1:
        Free-water-corrected axial diffusivity map in T1 native space.
    fw_md_t1:
        Free-water-corrected mean diffusivity map in T1 native space.
    wm_mask_no_cereb:
        Binary WM mask excluding cerebellum, in T1 native space.  This mask is
        *not* necessarily lesion-excluded — the function handles lesion exclusion
        for the territory denominators internally.
    lesion_t1:
        Binary lesion mask in T1 native space, or ``None`` when no stroke mask
        exists for this subject.
    territory_masks:
        Mapping ``{"ACA": Path, "MCA": Path, "PCA": Path}`` of binary territory
        masks in T1 native space (from :func:`split_territories`).
    tiv_mm3:
        Total intracranial volume in mm³ (from FreeSurfer ``aseg.stats``).
    alps_csv:
        Path to the ALPS CSV produced by iDIO ALPS (header ``ALPS_L,ALPS_R``).
    staged_outputs_dir:
        Directory containing ``5tt.nii.gz`` and ``aseg.nii.gz`` on the
        FreeSurfer conformed grid (typically ``pvs/Staged_Outputs/``).
    masks_dir:
        Output directory for whole-brain tissue masks written by
        :func:`build_wholebrain_tissue_masks_T1grid`.

    Returns
    -------
    ``dict`` with keys in :data:`STATS_COLUMNS` order (31 keys).
    """
    # ------------------------------------------------------------------ load
    pvs_img = nib.load(str(pvs_map_t1))
    pvs_data = pvs_img.get_fdata()

    fw_f_data = nib.load(str(fw_f_t1)).get_fdata()
    fw_ad_data = nib.load(str(fw_ad_t1)).get_fdata()
    fw_md_data = nib.load(str(fw_md_t1)).get_fdata()

    wm_no_cereb_bool = nib.load(str(wm_mask_no_cereb)).get_fdata().astype(bool)

    if lesion_t1 is not None:
        lesion_bool = nib.load(str(lesion_t1)).get_fdata().astype(bool)
    else:
        lesion_bool = np.zeros_like(pvs_data, dtype=bool)

    # ------------------------------------------------------------------ whole-brain
    pvs_bool = pvs_data > 0

    wm_pvs_voxels = int(pvs_bool.sum())
    wm_pvs_pct_tiv = (
        wm_pvs_voxels / tiv_mm3 * 100.0 if tiv_mm3 > 0 else float("nan")
    )
    wm_mean_f = _nan_safe_mean(fw_f_data, pvs_bool)
    wm_mean_ad = _nan_safe_mean(fw_ad_data, pvs_bool)
    wm_mean_md = _nan_safe_mean(fw_md_data, pvs_bool)

    alps_l, alps_r = _read_alps_csv(alps_csv)

    # ------------------------------------------------------------------ per territory
    row: dict = {
        "subject_id": subject_id,
        "session_id": session_id,
        "has_stroke_mask": has_stroke_mask,
        "WM_PVS_voxels": wm_pvs_voxels,
        "WM_PVS_pct_TIV": wm_pvs_pct_tiv,
        "WM_mean_F": wm_mean_f,
        "WM_mean_AD": wm_mean_ad,
        "WM_mean_MD": wm_mean_md,
        "ALPS_L": alps_l,
        "ALPS_R": alps_r,
    }

    for territory in ("ACA", "MCA", "PCA"):
        terr_bool = nib.load(str(territory_masks[territory])).get_fdata().astype(bool)

        # Territory denominator: WM ∩ territory ∩ ~lesion
        wm_in_terr = wm_no_cereb_bool & terr_bool & ~lesion_bool
        terr_vol = int(wm_in_terr.sum())

        # PVS in territory (already lesion-excluded upstream)
        pvs_in_terr = pvs_bool & terr_bool
        pvs_in_terr_voxels = int(pvs_in_terr.sum())

        pvs_pct_terr = (
            pvs_in_terr_voxels / terr_vol * 100.0 if terr_vol > 0 else float("nan")
        )

        row[f"{territory}_PVS_voxels"] = pvs_in_terr_voxels
        row[f"{territory}_PVS_pct_terr"] = pvs_pct_terr
        row[f"{territory}_mean_F"] = _nan_safe_mean(fw_f_data, pvs_in_terr)
        row[f"{territory}_mean_AD"] = _nan_safe_mean(fw_ad_data, pvs_in_terr)
        row[f"{territory}_mean_MD"] = _nan_safe_mean(fw_md_data, pvs_in_terr)

    # ------------------------------------------------------------------ whole-brain FW
    wb_masks = build_wholebrain_tissue_masks_T1grid(
        staged_outputs_dir=staged_outputs_dir,
        fw_f_t1_path=fw_f_t1,
        masks_dir=masks_dir,
        lesion_t1_path=lesion_t1,
    )
    for name in ("WB_WM", "WB_GM", "WB_WMGM"):
        row[f"{name}_voxels"] = int(wb_masks[name].sum())
        row[f"{name}_mean_F"] = _nan_safe_mean(fw_f_data, wb_masks[name])

    return row


# ---------------------------------------------------------------------------
# Per-session orchestrator — Task A9
# ---------------------------------------------------------------------------


def analyze_session(
    subject_path: Path,
    session_id: str,
    config,
    stroke_mask_dir: Path,
    idio_home: Path,
    threads: int = 4,
) -> dict:
    """Run all analyses for one session and return a 31-column stats dict.

    Orchestrates PVS, FWE, and ALPS analyses with per-stage resume gates so
    partial runs survive interruption.  Delegates to helpers from Tasks A1–A8.

    Parameters
    ----------
    subject_path:
        Path to the subject directory under ``derivatives/glym/``
        (e.g. ``derivatives/glym/sub-S001``).
    session_id:
        BIDS session identifier (e.g. ``"ses-baseline"``).
    config:
        ``GlymConfig`` instance supplying ``analyze_t1.pvs.threshold`` etc.
    stroke_mask_dir:
        Directory containing per-subject stroke mask NIfTI files.
    idio_home:
        Path to the iDIO installation (forwarded to ``run_alps``).
    threads:
        Thread count forwarded to CPU-bound helpers.

    Returns
    -------
    31-column ``dict`` from :func:`compute_session_stats`.
    """
    # ------------------------------------------------------------------ paths
    session_root = subject_path / session_id
    idio_dir = session_root / "idio"
    fs_dir = session_root / "freesurfer" / "recon"

    # iDIO preprocessed inputs
    brain_mgz = fs_dir / "mri" / "brain.mgz"
    t1_preprocessed = idio_dir / "Preprocessed_data" / "T1w_preprocessed.nii.gz"
    b0_ref = idio_dir / "Preprocessed_data" / "dwi_preprocessed-Average_b0.nii.gz"
    t1w_mask_in_dwi = idio_dir / "Preprocessed_data" / "T1w_mask_inDWIspace.nii.gz"
    dwi_preprocessed = idio_dir / "Preprocessed_data" / "dwi_preprocessed.nii.gz"
    dwi_bval = idio_dir / "Preprocessed_data" / "dwi_preprocessed.bval"
    dwi_bvec = idio_dir / "Preprocessed_data" / "dwi_preprocessed.bvec"
    fa_file = idio_dir / "5_DTIFIT" / "idio_FA.nii.gz"
    str2epi_mat = idio_dir / "4_T1preproc" / "Reg_matrix" / "str2epi.mat"
    epi2str_mat = idio_dir / "4_T1preproc" / "Reg_matrix" / "epi2str.mat"
    aseg_stats = fs_dir / "stats" / "aseg.stats"

    # Output directories
    masks_dir = session_root / "masks"
    pvs_dir = session_root / "pvs"
    fwe_dir = session_root / "fwe"
    alps_dir = session_root / "alps"
    atlas_dir = session_root / "atlas"

    # ------------------------------------------------------------------ step 1: stroke mask
    lesion_src = find_stroke_mask(subject_path.name, stroke_mask_dir)
    has_stroke_mask = bool(
        lesion_src is not None
        and np.any(nib.load(str(lesion_src)).get_fdata())
    )

    # ------------------------------------------------------------------ step 2: reslice lesion onto T1
    if lesion_src is not None and has_stroke_mask:
        lesion_t1 = masks_dir / "lesion_T1.nii.gz"
        if not lesion_t1.exists():
            reslice_lesion_to_t1(lesion_src, t1_preprocessed, lesion_t1)
    else:
        lesion_t1 = None

    masks_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ step 3: PVS via PVSMapping.sh
    # The script outputs in FreeSurfer-conformed 256³ T1 space (brain.mgz grid).
    # We do post-hoc lesion subtraction below; lesion was resliced onto the
    # BIDS T1 grid in step 2, so we'll resample everything to the BIDS T1
    # grid before stats.
    pvs_map_fs = pvs_dir / "PVS_Mapping.nii.gz"
    if not pvs_map_fs.exists():
        run_pvs_via_pvsmapping_sh(
            recon_dir=fs_dir, out_dir=pvs_dir,
            threshold=config.analyze_t1.pvs.threshold, threads=threads,
        )
    atlas_t1_fs = pvs_dir / "Staged_Outputs" / "T1Atlas_Warped.nii.gz"
    wm_area_fs = pvs_dir / "Staged_Outputs" / "WM_area.nii.gz"

    # Resample PVSMapping outputs to BIDS T1 grid (lesion, FWE_T1 live there)
    pvs_map_t1grid = _resample_to_grid(
        pvs_map_fs, t1_preprocessed, pvs_dir / "PVS_Mapping_T1grid.nii.gz", order=0
    )
    atlas_t1 = _resample_to_grid(
        atlas_t1_fs, t1_preprocessed,
        atlas_dir / "T1Atlas_Warped_T1grid.nii.gz", order=0
    )
    wm_area_t1grid = _resample_to_grid(
        wm_area_fs, t1_preprocessed,
        masks_dir / "WM_area_T1grid.nii.gz", order=0
    )

    # ------------------------------------------------------------------ step 3.5: ventricle mask
    # PVSMapping.sh's WM_area still leaks ~60-130 ventricle voxels per session
    # (5tt partial volume at the ventricle wall). Build a strict aseg-derived
    # ventricle+CSF+choroid mask with 1-voxel dilation and subtract it from
    # both PVS_Mapping_T1grid and WM_area_T1grid. Cheap; always re-runs.
    ventricle_t1 = build_ventricle_mask_t1(
        fs_dir, t1_preprocessed, masks_dir / "ventricle_T1.nii.gz", dilate=1
    )

    # Combined ventricle (always) + lesion (when present) exclusion. Apply to
    # both the PVS map (numerator) and the WM area mask (territory denominator).
    exclusions: List[Optional[Path]] = [ventricle_t1, lesion_t1]
    pvs_map = apply_exclusion_masks(
        pvs_map_t1grid,
        exclusions,
        pvs_dir / "PVS_Mapping_T1grid_clean.nii.gz",
    )
    wm_area_t1 = apply_exclusion_masks(
        wm_area_t1grid,
        exclusions,
        masks_dir / "WM_area_T1grid_clean.nii.gz",
    )

    # ------------------------------------------------------------------ step 4: split territories (Level-1)
    territory_masks = split_territories_l1(atlas_t1, atlas_dir)

    # ------------------------------------------------------------------ step 5: lesion-excluded brain mask DWI
    if lesion_t1 is not None:
        lesion_dwi = masks_dir / "lesion_DWI.nii.gz"
        if not lesion_dwi.exists():
            warp_lesion_to_dwi(lesion_t1, str2epi_mat, b0_ref, lesion_dwi)
    else:
        lesion_dwi = None
    fwe_brain_mask_path = masks_dir / "brain_mask_DWI_lesion_excluded.nii.gz"
    fwe_brain_mask = build_lesion_excluded_brain_mask_dwi(
        t1w_mask_in_dwi, lesion_dwi, fwe_brain_mask_path
    )

    # ------------------------------------------------------------------ step 6: FWE
    fw_f = fwe_dir / "FW_F.nii.gz"
    if not fw_f.exists():
        fwe_dir.mkdir(parents=True, exist_ok=True)
        run_fwe(dwi_preprocessed, dwi_bval, dwi_bvec, fwe_brain_mask, fwe_dir)

    # ------------------------------------------------------------------ step 7: ALPS
    alps_csv = alps_dir / "ALPS.csv"
    if not alps_csv.exists():
        alps_dir.mkdir(parents=True, exist_ok=True)
        run_alps(fa_file, alps_dir, idio_home)

    # ------------------------------------------------------------------ step 8: warp FWE maps DWI → BIDS T1
    fw_f_t1 = fwe_dir / "FW_F_T1.nii.gz"
    if not fw_f_t1.exists():
        warp_fwe_to_t1(fwe_dir / "FW_F.nii.gz", epi2str_mat, t1_preprocessed, fw_f_t1)
    fw_ad_t1 = fwe_dir / "FW_AD_T1.nii.gz"
    if not fw_ad_t1.exists():
        warp_fwe_to_t1(fwe_dir / "FW_AD.nii.gz", epi2str_mat, t1_preprocessed, fw_ad_t1)
    fw_md_t1 = fwe_dir / "FW_MD_T1.nii.gz"
    if not fw_md_t1.exists():
        warp_fwe_to_t1(fwe_dir / "FW_MD.nii.gz", epi2str_mat, t1_preprocessed, fw_md_t1)

    # ------------------------------------------------------------------ step 9: TIV + stats
    tiv = parse_tiv(aseg_stats)
    return compute_session_stats(
        subject_id=subject_path.name,
        session_id=session_id,
        has_stroke_mask=has_stroke_mask,
        pvs_map_t1=pvs_map,
        fw_f_t1=fw_f_t1,
        fw_ad_t1=fw_ad_t1,
        fw_md_t1=fw_md_t1,
        wm_mask_no_cereb=wm_area_t1,
        lesion_t1=lesion_t1,
        territory_masks=territory_masks,
        tiv_mm3=tiv,
        alps_csv=alps_csv,
        staged_outputs_dir=pvs_dir / "Staged_Outputs",
        masks_dir=masks_dir,
    )


# ---------------------------------------------------------------------------
# CLI — Task A10
# ---------------------------------------------------------------------------


def build_argparser() -> argparse.ArgumentParser:
    """Return the argument parser for the analyze_study CLI."""
    p = argparse.ArgumentParser(
        description="Session-aware regional analysis wrapper for a longitudinal BIDS study",
    )
    p.add_argument(
        "-c", "--config",
        type=Path,
        required=True,
        help="Path to the glym config JSON file",
    )
    p.add_argument(
        "--subjects",
        type=str,
        default=None,
        help="Comma-separated subject codes to process (without sub- prefix, e.g. S007,S010)",
    )
    p.add_argument(
        "--sessions",
        type=str,
        default=None,
        help="Comma-separated session labels to process (without ses- prefix, e.g. baseline,90d)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="List planned sessions without running analyses",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of parallel workers (default: config.max_parallel_subjects)",
    )
    p.add_argument(
        "--skip-analyses",
        action="store_true",
        default=False,
        help=(
            "Re-extract stats only from existing pvs/fwe/alps/atlas outputs; "
            "do not run heavy stages"
        ),
    )
    return p


def run_main(args) -> int:
    """Programmatic entry point. Returns process exit code."""
    # 1. Load main glym config (bids_dir, cores_total, etc.)
    config = load_config(args.config)

    # 2. Load extra fields from raw JSON (stroke_mask_dir)
    with open(args.config) as f:
        raw = json.load(f)
    stroke_mask_dir = Path(raw["stroke_mask_dir"])
    idio_env = os.environ.get("iDIO_HOME")
    if not idio_env:
        raise SystemExit(
            "iDIO_HOME is not set. Run `glym setup` or export iDIO_HOME "
            "to point at your iDIO install."
        )
    idio_home = Path(idio_env)

    # 3. Set up logger
    logger = setup_logger(config.logs_dir, name="analyze_study")

    # 4. Discover completed sessions
    sessions = discover_sessions_completed(config.derivatives_dir)

    # Apply --subjects filter (matches sub-<code>)
    if args.subjects:
        codes = {c.strip() for c in args.subjects.split(",")}
        sessions = [
            (p, s) for p, s in sessions
            if p.name.replace("sub-", "") in codes
        ]

    # Apply --sessions filter (matches ses-<label>)
    if args.sessions:
        labels = {l.strip() for l in args.sessions.split(",")}
        sessions = [
            (p, s) for p, s in sessions
            if s.replace("ses-", "") in labels
        ]

    # 5. Dry-run: print and exit
    if args.dry_run:
        for subject_path, session_id in sessions:
            print(f"{subject_path.name} {session_id}")
        return 0

    # 6. No sessions left
    if not sessions:
        print("WARNING: no completed sessions match filters", file=sys.stderr)
        return 0

    # 7. Workers + threads
    n_sessions = len(sessions)
    requested = args.workers if args.workers is not None else config.max_parallel_subjects
    workers = max(1, min(requested, n_sessions))
    threads = calculate_threads(config.cores_total, workers)
    logger.info(
        f"Processing {n_sessions} sessions with {workers} workers, {threads} threads each"
    )

    # 8. Run in parallel; collect rows
    rows = []
    failures = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_to_session = {
            pool.submit(
                analyze_session,
                subject_path, session_id, config,
                stroke_mask_dir, idio_home, threads,
            ): (subject_path, session_id)
            for subject_path, session_id in sessions
        }
        for future in as_completed(future_to_session):
            sp, sid = future_to_session[future]
            label = f"{sp.name}/{sid}"
            try:
                row = future.result()
                rows.append(row)
                logger.info(f"[{label}] done")
            except Exception as exc:
                failures += 1
                logger.error(f"[{label}] failed: {exc}\n{traceback.format_exc()}")

    # 9. Aggregate to Excel + CSV
    if not rows:
        logger.error("No sessions completed successfully; no Excel written")
        return 1
    df = pd.DataFrame(rows, columns=STATS_COLUMNS)
    df = df.sort_values(["subject_id", "session_id"])

    df_defs = pd.DataFrame(COLUMN_DEFINITIONS, columns=["column", "description"])

    # Split into one sheet per session actually present in the data, rather
    # than assuming fixed "ses-baseline"/"ses-90d" labels — the example
    # config's `study.cohorts[].timepoints` can define arbitrary session IDs.
    out_xlsx = config.derivatives_dir / "analyses_summary.xlsx"
    session_counts = []
    with pd.ExcelWriter(out_xlsx) as writer:
        for sid, g in df.groupby("session_id", sort=True):
            sheet_name = str(sid)
            if sheet_name.startswith("ses-"):
                sheet_name = sheet_name[len("ses-"):]
            sheet_name = (sheet_name or str(sid))[:31]  # Excel sheet name limit
            g.to_excel(writer, sheet_name=sheet_name, index=False)
            session_counts.append(f"{sheet_name}={len(g)}")
        df_defs.to_excel(writer, sheet_name="definitions", index=False)

    # One CSV mirror with all rows — for grep-ability / scripted downstream
    # use. Sheet split lives only in the Excel.
    out_csv = config.derivatives_dir / "analyses_summary.csv"
    df.to_csv(out_csv, index=False)

    logger.info(
        f"Wrote {len(rows)} rows to {out_xlsx} "
        f"({', '.join(session_counts)}, definitions={len(df_defs)})"
    )
    logger.info(f"Done. successes={len(rows)} failures={failures}")
    return 0


def main() -> int:
    """CLI entry point."""
    args = build_argparser().parse_args()
    return run_main(args)


if __name__ == "__main__":
    sys.exit(main())
