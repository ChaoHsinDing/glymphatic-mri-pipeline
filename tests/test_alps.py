"""Tests for glym.alps. FSL and ANTs are replaced by fakes; all data are synthetic."""

import csv
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

import glym.alps.index as index
import glym.analyze_dwi as adwi
from glym.alps.rois import (
    ALPS_ROIS,
    ATLAS_AFFINE,
    ATLAS_SHAPE,
    build_roi_masks,
    find_jhu_atlas,
)
from glym.config import GlymConfig
from glym.preprocess import copy_dti_outputs
from glym.validate import DWIInfo, SubjectCapabilities

# Diffusivities in 1e-3 mm2/s. All six differ, so that no swap goes unnoticed.
LEFT = {"xx": 0.60, "xy": 0.05, "xz": 0.07, "yy": 0.40, "yz": 0.03, "zz": 0.50}
RIGHT = {"xx": 0.80, "xy": 0.05, "xz": 0.07, "yy": 0.40, "yz": 0.03, "zz": 0.50}


def expected_alps(components, n_projection, n_association):
    pooled = (n_projection * components["yy"] + n_association * components["zz"]) / (
        n_projection + n_association)
    return components["xx"] / pooled


ALPS_LEFT = expected_alps(LEFT, 675, 451)
ALPS_RIGHT = expected_alps(RIGHT, 662, 448)


@pytest.fixture
def left_side():
    """Template voxels left of the midline (negative MNI x)."""
    x = ATLAS_AFFINE[0, 0] * np.arange(ATLAS_SHAPE[0]) + ATLAS_AFFINE[0, 3]
    side = np.zeros(ATLAS_SHAPE, dtype=bool)
    side[x < 0] = True
    return side


@pytest.fixture
def fake_labels(left_side):
    """Label image that holds the expected ROI voxels, plus voxels to be ignored."""
    labels = np.zeros(ATLAS_SHAPE, dtype=np.uint8)
    slab = np.zeros(ATLAS_SHAPE, dtype=bool)
    slab[:, :, 48:53] = True
    for roi in ALPS_ROIS:
        side = left_side if roi.name.startswith("left") else ~left_side
        free = np.flatnonzero(slab & side & (labels == 0))
        # Spread the voxels over all five slices, first and last included.
        chosen = free[np.linspace(0, free.size - 1, roi.expected_voxels).astype(int)]
        assert np.unique(chosen).size == roi.expected_voxels
        labels.flat[chosen] = np.resize(roi.jhu_labels, chosen.size)
        # Same tracts just outside the slab.
        labels[:, :5, 47][side[:, :5, 47]] = roi.jhu_labels[0]
        labels[:, :5, 53][side[:, :5, 53]] = roi.jhu_labels[0]
    labels[:, 0, 50][labels[:, 0, 50] == 0] = 3  # another tract inside the slab
    return labels


@pytest.fixture
def fsl_dir(tmp_path, monkeypatch, write_nifti, fake_labels):
    jhu = tmp_path / "fsl" / "data" / "atlases" / "JHU"
    write_nifti(fake_labels, jhu / "JHU-ICBM-labels-2mm.nii.gz", ATLAS_AFFINE)
    write_nifti(np.ones(ATLAS_SHAPE, np.float32), jhu / "JHU-ICBM-FA-2mm.nii.gz", ATLAS_AFFINE)
    monkeypatch.setenv("FSLDIR", str(tmp_path / "fsl"))
    return tmp_path / "fsl"


@pytest.fixture
def masks(fsl_dir):
    return build_roi_masks(find_jhu_atlas()[0])


def tensor_by_side(left_side, left=LEFT, right=RIGHT):
    return {c: np.where(left_side, left[c], right[c]) for c in LEFT}


def save_ants_tensor(tensor, path, order=("xx", "xy", "yy", "xz", "yz", "zz")):
    """Write a symmetric-matrix NIfTI the way ANTs does (lower triangle)."""
    data = np.stack([tensor[c] for c in order], axis=-1)[:, :, :, np.newaxis, :]
    img = nib.Nifti1Image(data.astype(np.float32), ATLAS_AFFINE)
    img.header.set_intent("symmetric matrix", (0,))
    nib.save(img, str(path))


# --- ROIs -------------------------------------------------------------------

def test_roi_definition():
    labels = {roi.name: set(roi.jhu_labels) for roi in ALPS_ROIS}
    assert labels == {
        "left_projection": {26, 28}, "right_projection": {25, 27},
        "left_association": {42}, "right_association": {41},
    }


def test_build_roi_masks(masks, left_side):
    assert {n: int(m.sum()) for n, m in masks.items()} == {
        "left_projection": 675, "left_association": 451,
        "right_projection": 662, "right_association": 448,
    }
    assert sum(m.astype(int) for m in masks.values()).max() == 1  # no overlap
    for name, mask in masks.items():
        assert mask.any(axis=(0, 1)).nonzero()[0].tolist() == [48, 49, 50, 51, 52]
        assert not (mask & (left_side != name.startswith("left"))).any()


def test_build_roi_masks_rejects_other_atlas_version(fsl_dir, write_nifti, fake_labels):
    first = np.argwhere((fake_labels == 42) & (np.arange(91) == 50))[0]
    fake_labels[tuple(first)] = 0
    path = write_nifti(fake_labels, fsl_dir / "labels.nii.gz", ATLAS_AFFINE)
    with pytest.raises(ValueError, match="left_association has 450 voxels, expected 451"):
        build_roi_masks(path)


def test_build_roi_masks_rejects_other_grid(fsl_dir, write_nifti, fake_labels):
    flipped = ATLAS_AFFINE @ np.diag([-1, 1, 1, 1])
    path = write_nifti(fake_labels, fsl_dir / "labels.nii.gz", flipped)
    with pytest.raises(ValueError, match="grid"):
        build_roi_masks(path)


def test_find_jhu_atlas_without_fsl(tmp_path, monkeypatch):
    monkeypatch.delenv("FSLDIR", raising=False)
    with pytest.raises(FileNotFoundError, match="FSLDIR"):
        find_jhu_atlas()
    with pytest.raises(FileNotFoundError, match="JHU-ICBM-labels-2mm"):
        find_jhu_atlas(tmp_path)


# --- Index ------------------------------------------------------------------

def test_known_alps_value(masks, left_side):
    row = index.compute_alps(tensor_by_side(left_side), np.ones(ATLAS_SHAPE), masks)
    assert row["ALPS_L"] == pytest.approx(ALPS_LEFT)
    assert row["ALPS_R"] == pytest.approx(ALPS_RIGHT)
    assert row["ALPS_mean"] == pytest.approx((ALPS_LEFT + ALPS_RIGHT) / 2)
    assert row["left_projection_voxels"] == 675
    assert row["right_association_Dxx"] == pytest.approx(0.80)
    assert row["left_projection_Dyy"] == pytest.approx(0.40)
    assert row["left_association_Dzz"] == pytest.approx(0.50)


def test_swapping_the_hemispheres_swaps_the_result(masks, left_side):
    fa = np.ones(ATLAS_SHAPE)
    row = index.compute_alps(tensor_by_side(left_side, LEFT, RIGHT), fa, masks)
    swapped = index.compute_alps(tensor_by_side(left_side, RIGHT, LEFT), fa, masks)
    assert row["ALPS_L"] < row["ALPS_R"]
    assert swapped["ALPS_L"] > swapped["ALPS_R"]
    assert swapped["ALPS_L"] == pytest.approx(expected_alps(RIGHT, 675, 451))
    assert swapped["ALPS_R"] == pytest.approx(expected_alps(LEFT, 662, 448))


def test_component_order_on_disk(tmp_path, left_side):
    tensor = tensor_by_side(left_side)
    save_ants_tensor(tensor, tmp_path / "t.nii.gz")
    loaded = index.load_template_tensor(tmp_path / "t.nii.gz")
    for component, values in tensor.items():
        np.testing.assert_allclose(loaded[component], values, rtol=1e-6)


def test_swap_of_dyy_and_dxz_changes_the_index(tmp_path, masks, left_side):
    # A file in FSL order has Dxz where ANTs writes Dyy.
    save_ants_tensor(tensor_by_side(left_side), tmp_path / "t.nii.gz",
                     order=("xx", "xy", "xz", "yy", "yz", "zz"))
    loaded = index.load_template_tensor(tmp_path / "t.nii.gz")
    row = index.compute_alps(loaded, np.ones(ATLAS_SHAPE), masks)
    assert row["ALPS_L"] != pytest.approx(ALPS_LEFT, rel=0.2)


def test_plain_4d_tensor_is_rejected_in_template_space(tmp_path, write_nifti):
    path = write_nifti(np.ones(ATLAS_SHAPE + (6,), np.float32), tmp_path / "t.nii.gz", ATLAS_AFFINE)
    with pytest.raises(ValueError, match="symmetric-matrix"):
        index.load_template_tensor(path)


def test_fa_mask(masks, left_side):
    tensor = tensor_by_side(left_side)
    fa = np.full(ATLAS_SHAPE, 0.5)
    excluded = np.zeros(ATLAS_SHAPE, dtype=bool)
    excluded.flat[np.flatnonzero(masks["left_projection"])[:75]] = True
    fa[excluded] = 0.2  # the threshold itself is excluded
    tensor["xx"][excluded] = 100.0
    row = index.compute_alps(tensor, fa, masks)
    assert row["left_projection_voxels"] == 600
    assert row["ALPS_L"] == pytest.approx(expected_alps(LEFT, 600, 451))

    with pytest.raises(ValueError, match="No voxel with FA > 0.2"):
        index.compute_alps(tensor, np.zeros(ATLAS_SHAPE), masks)


def test_empty_tensor_is_an_error(masks):
    zeros = {c: np.zeros(ATLAS_SHAPE) for c in LEFT}
    with pytest.raises(ValueError, match="not positive"):
        index.compute_alps(zeros, np.ones(ATLAS_SHAPE), masks)


# --- Full run with fake ANTs ------------------------------------------------

class FakeAnts:
    """Stands in for run_command: writes what each ANTs tool would write."""

    def __init__(self):
        self.calls = []
        self.silent_failure = None  # tool that ends without an output

    def __call__(self, cmd, env=None, **kwargs):
        self.calls.append(cmd)
        tool = cmd[0]
        if tool == self.silent_failure:
            return
        if tool == "ImageMath":
            _, _, out, operation, prefix, extension = cmd
            assert operation == "ComponentTo3DTensor"
            save_ants_tensor({c: nib.load(f"{prefix}{c}{extension}").get_fdata() for c in LEFT}, out)
        elif tool == "antsRegistrationSyNQuick.sh":
            prefix = cmd[cmd.index("-o") + 1]
            for suffix in ("0GenericAffine.mat", "1Warp.nii.gz", "Warped.nii.gz"):
                Path(prefix + suffix).write_text("")
        elif tool == "antsApplyTransforms":
            # The native image is already on the template grid: copy it.
            source, target = cmd[cmd.index("-i") + 1], cmd[cmd.index("-o") + 1]
            Path(target).write_bytes(Path(source).read_bytes())
        else:
            raise AssertionError(f"unexpected tool {tool}")

    def tools(self):
        return [cmd[0] for cmd in self.calls]


@pytest.fixture
def fake_ants(monkeypatch):
    fake = FakeAnts()
    monkeypatch.setattr(index, "run_command", fake)
    monkeypatch.setattr(index, "get_command_version", lambda *a, **k: "ANTs Version: v2.6.2")
    return fake


@pytest.fixture
def native(tmp_path, write_nifti, left_side):
    """FA map and FSL-order tensor of a synthetic subject."""
    tensor = tensor_by_side(left_side)
    data = np.stack([tensor[c] for c in ("xx", "xy", "xz", "yy", "yz", "zz")], axis=-1)
    write_nifti(data.astype(np.float32), tmp_path / "dti" / "tensor.nii.gz", ATLAS_AFFINE)
    return write_nifti(np.full(ATLAS_SHAPE, 0.5, np.float32),
                       tmp_path / "dti" / "FA.nii.gz", ATLAS_AFFINE)


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_run_alps_end_to_end(tmp_path, fsl_dir, fake_ants, native, monkeypatch):
    monkeypatch.delenv("iDIO_HOME", raising=False)
    out = tmp_path / "alps"
    result = index.run_alps(native, out)

    rows = read_rows(result["alps_file"])
    assert len(rows) == 1
    assert list(rows[0])[:4] == ["ALPS_L", "ALPS_R", "ALPS_mean", "FA_threshold"]
    assert float(rows[0]["ALPS_L"]) == pytest.approx(ALPS_LEFT, rel=1e-6)
    assert float(rows[0]["ALPS_R"]) == pytest.approx(ALPS_RIGHT, rel=1e-6)
    for roi in ALPS_ROIS:
        saved = nib.load(str(out / f"roi_{roi.name}.nii.gz"))
        assert saved.get_fdata().sum() == roi.expected_voxels

    # Second run: registration reused, result rewritten and not appended.
    index.run_alps(native, out)
    assert fake_ants.tools().count("antsRegistrationSyNQuick.sh") == 1
    assert len(read_rows(out / "ALPS_index.csv")) == 1


@pytest.mark.parametrize("tool", [
    "ImageMath", "antsRegistrationSyNQuick.sh", "antsApplyTransforms"])
def test_failed_rerun_leaves_no_old_result(tmp_path, fsl_dir, fake_ants, native, tool):
    out = tmp_path / "alps"
    index.run_alps(native, out)
    (out / "fa_to_template_1Warp.nii.gz").unlink()
    fake_ants.silent_failure = tool
    with pytest.raises(RuntimeError, match="did not write"):
        index.run_alps(native, out)
    assert not (out / "ALPS_index.csv").exists()


@pytest.mark.parametrize("x_direction, sign", [(-1, 1), (1, -1)])
def test_fsl_x_axis_convention(tmp_path, write_nifti, fake_ants, x_direction, sign):
    # FSL mirrors x for images in neurological order (positive determinant).
    data = np.zeros((2, 2, 2, 6), np.float32) + np.array(list(LEFT.values()), np.float32)
    src = write_nifti(data, tmp_path / "tensor.nii.gz", np.diag([x_direction, 1, 1, 1]))
    index.convert_fsl_tensor(src, tmp_path / "native_tensor.nii.gz")
    stored = nib.load(str(tmp_path / "native_tensor.nii.gz")).get_fdata()[0, 0, 0, 0]
    expected = [0.60, sign * 0.05, 0.40, sign * 0.07, 0.03, 0.50]  # xx xy yy xz yz zz
    np.testing.assert_allclose(stored, expected, rtol=1e-6)


@pytest.mark.parametrize("version, warns", [
    ("ANTs Version: v2.5.4", True), ("2.6.1", True), ("ANTs Version: v2.6.2", False),
    ("ANTs Version: 2.10.0.dev1", False), (None, False)])
def test_old_ants_warning(monkeypatch, caplog, version, warns):
    monkeypatch.setattr(index, "get_command_version", lambda *a, **k: version)
    with caplog.at_level("WARNING"):
        index._warn_if_old_ants()
    assert bool(caplog.records) is warns


# --- Pipeline ---------------------------------------------------------------

def test_preprocess_copies_the_tensor(tmp_path):
    dti, out = tmp_path / "5_DTIFIT", tmp_path / "preprocess"
    dti.mkdir()
    out.mkdir()
    for name in ("FA", "MD", "tensor", "V1"):
        (dti / f"idio_{name}.nii.gz").write_text(name)
    copy_dti_outputs(dti, out)
    assert {p.name: p.read_text() for p in out.iterdir()} == {
        "FA.nii.gz": "FA", "MD.nii.gz": "MD", "tensor.nii.gz": "tensor"}
    assert index.find_tensor_file(out / "FA.nii.gz") == out / "tensor.nii.gz"


def test_tensor_falls_back_to_idio_output(tmp_path):
    # Subjects preprocessed before the tensor was copied.
    dti = tmp_path / "idio" / "5_DTIFIT"
    dti.mkdir(parents=True)
    (dti / "idio_tensor.nii.gz").write_text("")
    assert index.find_tensor_file(tmp_path / "preprocess" / "FA.nii.gz") == dti / "idio_tensor.nii.gz"


def _analyze(tmp_path, write_nifti):
    subject = tmp_path / "bids" / "sub-01"
    subject.mkdir(parents=True)
    cfg = GlymConfig(bids_dir=tmp_path / "bids")
    pre = cfg.subject_dir("sub-01") / "preprocess"
    for name in ("dwi_preprocessed", "T1w_mask_inDWIspace", "FA"):
        write_nifti(np.ones((3, 3, 3), np.float32), pre / f"{name}.nii.gz")
    caps = SubjectCapabilities("sub-01", subject, dwi=DWIInfo(num_shells=1), can_run_alps=True)
    return adwi.analyze_subject(subject, 1, cfg, modules=["alps"], capabilities=caps)


def test_failed_alps_is_reported_as_failed(tmp_path, write_nifti):
    result = _analyze(tmp_path, write_nifti)  # no tensor file
    assert result.analyses["alps"].status == "failed"
    assert "Tensor file not found" in result.analyses["alps"].reason
    assert result.status == "partial"


def test_successful_alps_is_reported_as_completed(tmp_path, write_nifti, monkeypatch):
    monkeypatch.setattr(adwi, "run_alps", lambda *a, **k: {"alps_file": "ALPS_index.csv"})
    result = _analyze(tmp_path, write_nifti)
    assert result.analyses["alps"].status == "completed"
    assert result.analyses["alps"].outputs == ["ALPS_index.csv"]
    assert result.status == "completed"
