"""Retrofit tests for glym.convert filesystem helpers (no dcm2niix invoked)."""

from glym.convert import extract_subject_id, find_dicom_dirs, organize_to_bids


def _dicom_dir(root, subject, scan):
    d = root / subject / "study" / scan
    d.mkdir(parents=True)
    (d / "image.dcm").write_text("x")
    return d


class TestFindDicomDirs:
    def test_matches_t1_and_dwi_skips_tracew(self, tmp_path):
        _dicom_dir(tmp_path, "S001_1", "T1_MPRAGE_0002")
        _dicom_dir(tmp_path, "S001_1", "DTI_B1000_0015")
        _dicom_dir(tmp_path, "S001_1", "DTI_TRACEW_0016")
        found = find_dicom_dirs(
            tmp_path, {"t1": "T1*", "dwi": "DTI*"}, ["*TRACEW*"]
        )
        by_name = {p.name: mod for p, mod in found}
        assert by_name == {"T1_MPRAGE_0002": "t1", "DTI_B1000_0015": "dwi"}
        assert "DTI_TRACEW_0016" not in by_name

    def test_no_dicom_files_returns_empty(self, tmp_path):
        (tmp_path / "T1_something").mkdir()
        assert find_dicom_dirs(tmp_path, {"t1": "T1*", "dwi": "DTI*"}, []) == []

    def test_uppercase_extension_detected(self, tmp_path):
        d = tmp_path / "S1" / "T1_scan"
        d.mkdir(parents=True)
        (d / "IMG.DCM").write_text("x")
        found = find_dicom_dirs(tmp_path, {"t1": "T1*", "dwi": "DTI*"}, [])
        assert [(p.name, m) for p, m in found] == [("T1_scan", "t1")]


class TestExtractSubjectId:
    def test_strips_non_alphanumeric_and_adds_prefix(self, tmp_path):
        path = tmp_path / "S_001@x" / "study" / "scan"
        assert extract_subject_id(path, tmp_path) == "sub-S001x"

    def test_already_prefixed_is_reprefixed_after_strip(self, tmp_path):
        # non-alnum strip removes the hyphen -> "sub07" -> re-prefixed
        path = tmp_path / "sub-07" / "scan"
        assert extract_subject_id(path, tmp_path) == "sub-sub07"

    def test_outside_root_returns_none(self, tmp_path):
        outside = tmp_path.parent / "elsewhere" / "scan"
        assert extract_subject_id(outside, tmp_path) is None


class TestOrganizeToBids:
    def test_dwi_files_renamed_into_bids(self, tmp_path):
        src = tmp_path / "src"
        src.mkdir()
        files = []
        for name in ["out_dwi.nii.gz", "out_dwi.bval",
                     "out_dwi.bvec", "out_dwi.json"]:
            f = src / name
            f.write_text("x")
            files.append(f)
        bids = tmp_path / "bids"
        organize_to_bids(files, bids, "sub-01", "dwi")
        out = bids / "sub-01" / "dwi"
        assert sorted(p.name for p in out.glob("*")) == [
            "sub-01_dwi.bval", "sub-01_dwi.bvec",
            "sub-01_dwi.json", "sub-01_dwi.nii.gz",
        ]

    def test_t1_files_renamed_into_bids(self, tmp_path):
        src = tmp_path / "src"
        src.mkdir()
        files = []
        for name in ["t1.nii.gz", "t1.json"]:
            f = src / name
            f.write_text("x")
            files.append(f)
        bids = tmp_path / "bids"
        organize_to_bids(files, bids, "sub-01", "t1")
        out = bids / "sub-01" / "anat"
        assert sorted(p.name for p in out.glob("*")) == [
            "sub-01_T1w.json", "sub-01_T1w.nii.gz",
        ]
