"""ALPS index: registration to the JHU FA template and index computation.

Based on in-house code by HeatherHsu (v1.0, 2021).

For each hemisphere, with the voxels of the projection and association ROI
pooled and restricted to FA above a threshold in template space::

    ALPS = mean(Dxx in projection + association voxels)
           / mean(Dyy in projection voxels + Dzz in association voxels)

x is left-right, y is anterior-posterior, z is inferior-superior.
"""

import csv
import re
from pathlib import Path
from typing import Dict, Optional

import nibabel as nib
import numpy as np

from ..utils.logging import get_logger
from ..utils.subprocess import get_command_version, run_command
from .rois import (
    LEFT_ASSOCIATION,
    LEFT_PROJECTION,
    RIGHT_ASSOCIATION,
    RIGHT_PROJECTION,
    build_roi_masks,
    check_atlas_grid,
    find_jhu_atlas,
    save_roi_masks,
)

FA_THRESHOLD = 0.2

#: Component order of the 4D tensor written by FSL dtifit --save_tensor.
FSL_TENSOR_ORDER = ("xx", "xy", "xz", "yy", "yz", "zz")

#: Component order of a NIfTI symmetric-matrix image, which is what ANTs writes
#: (lower triangle, row by row). It is NOT the FSL order: Dyy comes before Dxz.
NIFTI_TENSOR_ORDER = ("xx", "xy", "yy", "xz", "yz", "zz")

#: antsApplyTransforms rotates tensors together with the image since ANTs 2.6.1,
#: and 2.6.1 itself writes empty tensor images.
MIN_ANTS_VERSION = (2, 6, 2)

RESULT_FILE = "ALPS_index.csv"


def find_tensor_file(fa_file: Path) -> Path:
    """Find the FSL tensor that belongs to an FA map.

    Looks next to the FA map, then in the iDIO output of the same subject.

    Raises:
        FileNotFoundError: If there is no tensor file.
    """
    fa_dir = Path(fa_file).parent
    for directory in (fa_dir, fa_dir.parent / "idio" / "5_DTIFIT"):
        candidates = sorted(directory.glob("*tensor.nii.gz"))
        if candidates:
            return candidates[0]
    raise FileNotFoundError(f"Tensor file not found for {fa_file}")


def _require_output(path: Path, step: str) -> None:
    """Raise RuntimeError if a tool ended without writing its output."""
    if not path.exists():
        raise RuntimeError(f"{step} did not write {path}")


def _warn_if_old_ants() -> None:
    """Warn when this ANTs version does not rotate tensors on resampling."""
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", get_command_version("antsRegistration") or "")
    if match and tuple(int(n) for n in match.groups()) < MIN_ANTS_VERSION:
        get_logger().warning(
            f"    ANTs {match.group(0)} does not reorient tensors in antsApplyTransforms; "
            "ALPS then uses the axes of the native image, not of the template. "
            "Use ANTs 2.6.2 or later, and one version for the whole study"
        )


def convert_fsl_tensor(tensor_file: Path, output_file: Path, env: Optional[dict] = None) -> None:
    """Convert a 4D FSL tensor to the 3D tensor image that ANTs reads.

    ANTs expects components along the voxel axes. FSL uses the same axes, except
    that x is mirrored when the image is stored in neurological order (positive
    determinant); Dxy and Dxz then change sign.
    """
    img = nib.load(str(tensor_file))
    if len(img.shape) != 4 or img.shape[3] != len(FSL_TENSOR_ORDER):
        raise ValueError(f"Expected a 4D tensor with 6 volumes, got shape {img.shape}")
    data = img.get_fdata(dtype=np.float32)
    mirrored = ("xy", "xz") if np.linalg.det(img.affine[:3, :3]) > 0 else ()

    prefix = f"{output_file.name[:-len('.nii.gz')]}_"
    component_files = []
    for volume, component in enumerate(FSL_TENSOR_ORDER):
        values = data[..., volume]
        if component in mirrored:
            values = -values
        path = output_file.parent / f"{prefix}{component}.nii.gz"
        nib.save(nib.Nifti1Image(values, img.affine, img.header), str(path))
        component_files.append(path)

    output_file.unlink(missing_ok=True)
    run_command([
        "ImageMath", "3", str(output_file), "ComponentTo3DTensor",
        str(output_file.parent / prefix), ".nii.gz",
    ], env=env)
    _require_output(output_file, "ImageMath ComponentTo3DTensor")
    for path in component_files:
        path.unlink()


def register_fa_to_template(
    fa_file: Path, template_file: Path, output_dir: Path, env: Optional[dict] = None
) -> list:
    """Register the FA map to the template (rigid + affine + SyN).

    An existing complete registration in *output_dir* is reused.

    Returns:
        The antsApplyTransforms arguments that move native images to the template.
    """
    prefix = output_dir / "fa_to_template_"
    affine = Path(f"{prefix}0GenericAffine.mat")
    warp = Path(f"{prefix}1Warp.nii.gz")
    warped = Path(f"{prefix}Warped.nii.gz")  # written last
    if affine.exists() and warp.exists() and warped.exists():
        get_logger().info("    Reusing existing FA registration")
    else:
        run_command([
            "antsRegistrationSyNQuick.sh", "-d", "3",
            "-f", str(template_file), "-m", str(fa_file), "-o", str(prefix),
        ], env=env)
        for path in (affine, warp, warped):
            _require_output(path, "antsRegistrationSyNQuick.sh")
    return ["-t", str(warp), "-t", str(affine)]


def _apply_transforms(
    input_file: Path, output_file: Path, template_file: Path, transforms: list,
    tensor: bool = False, env: Optional[dict] = None,
) -> None:
    """Resample a scalar or tensor image to the template."""
    output_file.unlink(missing_ok=True)
    image_type = ["-e", "2"] if tensor else []
    run_command([
        "antsApplyTransforms", "-d", "3", *image_type,
        "-i", str(input_file), "-o", str(output_file), "-r", str(template_file), *transforms,
    ], env=env)
    _require_output(output_file, "antsApplyTransforms")


def load_template_tensor(tensor_file: Path) -> Dict[str, np.ndarray]:
    """Load a template-space tensor image written by ANTs.

    Returns:
        Dict mapping component name ("xx", "xy", ...) to a 3D array.

    Raises:
        ValueError: If the file is not a NIfTI symmetric-matrix image on the
            template grid, in which case the component order would be unknown.
    """
    img = nib.load(str(tensor_file))
    intent = img.header.get_intent()[0]
    if len(img.shape) != 5 or img.shape[3:] != (1, 6) or intent != "symmetric matrix":
        raise ValueError(
            f"Not a NIfTI symmetric-matrix image: {tensor_file} "
            f"(shape {img.shape}, intent {intent!r})"
        )
    check_atlas_grid(img, "Template-space tensor")
    data = img.get_fdata()
    return {name: data[..., 0, i] for i, name in enumerate(NIFTI_TENSOR_ORDER)}


def compute_alps(
    tensor: Dict[str, np.ndarray],
    fa: np.ndarray,
    masks: Dict[str, np.ndarray],
    fa_threshold: float = FA_THRESHOLD,
) -> Dict[str, float]:
    """Compute the ALPS index of both hemispheres.

    Args:
        tensor: Template-space tensor components by name.
        fa: Template-space FA map.
        masks: ROI masks by name, see :func:`glym.alps.rois.build_roi_masks`.
        fa_threshold: Only voxels with FA above this value are used.

    Returns:
        One result row: ALPS_L, ALPS_R, ALPS_mean, FA_threshold, and for each ROI
        the number of voxels used and the mean Dxx, Dyy and Dzz.

    Raises:
        ValueError: If an ROI is empty or a mean diffusivity is not positive.
    """
    used = {name: mask & (fa > fa_threshold) for name, mask in masks.items()}

    roi_columns = {}
    for name, mask in used.items():
        voxels = int(mask.sum())
        if voxels == 0:
            raise ValueError(f"No voxel with FA > {fa_threshold} in ROI {name}")
        roi_columns[f"{name}_voxels"] = voxels
        for component in ("xx", "yy", "zz"):
            mean = float(tensor[component][mask].mean())
            if not mean > 0:
                raise ValueError(f"Mean D{component} in ROI {name} is not positive ({mean})")
            roi_columns[f"{name}_D{component}"] = mean

    def hemisphere_index(projection: str, association: str) -> float:
        proj, assoc = used[projection], used[association]
        numerator = np.concatenate([tensor["xx"][proj], tensor["xx"][assoc]])
        denominator = np.concatenate([tensor["yy"][proj], tensor["zz"][assoc]])
        return float(numerator.mean() / denominator.mean())

    left = hemisphere_index(LEFT_PROJECTION.name, LEFT_ASSOCIATION.name)
    right = hemisphere_index(RIGHT_PROJECTION.name, RIGHT_ASSOCIATION.name)
    return {
        "ALPS_L": left,
        "ALPS_R": right,
        "ALPS_mean": (left + right) / 2,
        "FA_threshold": fa_threshold,
        **roi_columns,
    }


def run_alps(
    fa_file: Path,
    output_dir: Path,
    tensor_file: Optional[Path] = None,
    threads: int = 1,
    fa_threshold: float = FA_THRESHOLD,
) -> dict:
    """Run the ALPS analysis of one subject.

    Args:
        fa_file: Native-space FA map.
        output_dir: Output directory.
        tensor_file: Native-space FSL tensor (dtifit --save_tensor). If None, it
            is searched with :func:`find_tensor_file`.
        threads: Number of threads for ANTs.
        fa_threshold: FA threshold in template space.

    Returns:
        Dict with output file paths.

    Raises:
        Exception: Any failure is raised, and no result file is left behind.
    """
    logger = get_logger()
    logger.info("  Running ALPS analysis")

    fa_file = Path(fa_file)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result_file = output_dir / RESULT_FILE
    result_file.unlink(missing_ok=True)

    tensor_file = Path(tensor_file) if tensor_file else find_tensor_file(fa_file)
    labels_file, template_file = find_jhu_atlas()
    masks = build_roi_masks(labels_file)
    roi_files = save_roi_masks(masks, output_dir)

    _warn_if_old_ants()
    env = {"ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS": str(threads)}

    native_tensor = output_dir / "native_tensor.nii.gz"
    template_tensor = output_dir / "template_tensor.nii.gz"
    template_fa = output_dir / "template_fa.nii.gz"

    convert_fsl_tensor(tensor_file, native_tensor, env)
    transforms = register_fa_to_template(fa_file, template_file, output_dir, env)
    _apply_transforms(native_tensor, template_tensor, template_file, transforms,
                      tensor=True, env=env)
    _apply_transforms(fa_file, template_fa, template_file, transforms, env=env)

    row = compute_alps(
        load_template_tensor(template_tensor),
        nib.load(str(template_fa)).get_fdata(),
        masks,
        fa_threshold,
    )
    with open(result_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    logger.info(f"    Saved: {RESULT_FILE}")

    return {
        "alps_file": str(result_file),
        **{f"roi_{name}": str(path) for name, path in roi_files.items()},
    }
