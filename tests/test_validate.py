"""Retrofit tests for glym.validate shell clustering and capability flags."""

import numpy as np
import pytest

from glym.validate import (
    BVALUE_CLUSTER_THRESHOLD,
    AnalysisResult,
    SubjectResult,
    cluster_bvalues,
    validate_subject,
)


class TestClusterBvalues:
    def test_groups_within_tolerance(self):
        shells = cluster_bvalues(np.array([0, 0, 990, 1010, 2000]))
        assert set(shells.keys()) == {0, 990, 2000}
        assert shells[0] == [0, 1]
        assert shells[990] == [2, 3]      # 1010 is within 100 of 990
        assert shells[2000] == [4]

    def test_boundary_exactly_at_threshold_is_grouped(self):
        # abs(1100 - 1000) == 100 == threshold -> same shell (<=)
        shells = cluster_bvalues(np.array([1000, 1100]))
        assert list(shells.keys()) == [1000]
        assert shells[1000] == [0, 1]

    def test_just_over_threshold_is_separate(self):
        shells = cluster_bvalues(np.array([1000, 1101]))
        assert set(shells.keys()) == {1000, 1101}

    def test_rounds_floats_before_clustering(self):
        shells = cluster_bvalues(np.array([999.6, 1000.4]))
        assert list(shells.keys()) == [1000]

    def test_threshold_constant_is_100(self):
        assert BVALUE_CLUSTER_THRESHOLD == 100


class TestCapabilityFlags:
    def test_multishell_enables_everything(self, make_bids_subject):
        caps = validate_subject(make_bids_subject())
        assert caps.dwi.num_shells == 2
        assert caps.dwi.total_directions == 12
        assert caps.can_run_dti is True
        assert caps.can_run_fwe is True
        assert caps.can_run_tti is True
        assert caps.can_run_alps is True
        assert caps.can_run_pvs is True
        assert caps.errors == []

    def test_single_shell_b1000_disables_fwe_tti_keeps_alps(self, make_bids_subject):
        subj = make_bids_subject(bvals=[0, 0, 1000, 1000, 1000, 1000, 1000, 1000])
        caps = validate_subject(subj)
        assert caps.dwi.num_shells == 1
        assert caps.can_run_dti is True
        assert caps.can_run_fwe is False
        assert caps.can_run_tti is False
        assert caps.can_run_alps is True
        assert any("FWE, TTI require" in w for w in caps.warnings)

    @pytest.mark.parametrize("bvalue, enabled, warned", [
        (690, False, False),
        (700, True, True),
        (790, True, True),
        (800, True, False),
        (1200, True, False),
        (1210, True, True),
        (1500, True, True),
        (1600, True, True),
        (1610, False, False),
        (3000, False, False),
    ])
    def test_alps_shell_range(self, make_bids_subject, bvalue, enabled, warned):
        caps = validate_subject(make_bids_subject(bvals=[0] + [bvalue] * 6))
        assert caps.can_run_dti is True
        assert caps.can_run_alps is enabled
        assert any("outside the usual" in w for w in caps.warnings) is warned
        assert any("found for ALPS" in w for w in caps.warnings) is not enabled

    def test_b1500_b3000_data_enables_alps_with_warning(self, make_bids_subject):
        caps = validate_subject(make_bids_subject(bvals=[0] + [1500] * 6 + [3000] * 6))
        assert caps.can_run_alps is True
        assert any("outside the usual" in w for w in caps.warnings)

    def test_usual_shell_silences_alps_warning(self, make_bids_subject):
        caps = validate_subject(make_bids_subject(bvals=[0] + [1000] * 6 + [1500] * 6))
        assert caps.can_run_alps is True
        assert not any("outside the usual" in w for w in caps.warnings)

    def test_too_few_directions_disables_dti_and_alps(self, make_bids_subject):
        subj = make_bids_subject(bvals=[0, 1000, 1000, 1000, 1000])  # 4 directions
        caps = validate_subject(subj)
        assert caps.dwi.total_directions == 4
        assert caps.can_run_dti is False
        assert caps.can_run_alps is False
        assert any("minimum 6 for DTI" in w for w in caps.warnings)

    def test_six_directions_is_the_dti_boundary(self, make_bids_subject):
        subj = make_bids_subject(bvals=[0, 1000, 1000, 1000, 1000, 1000, 1000])
        caps = validate_subject(subj)
        assert caps.dwi.total_directions == 6
        assert caps.can_run_dti is True

    def test_low_res_t1_warns_but_pvs_stays_enabled(self, make_bids_subject):
        caps = validate_subject(make_bids_subject(t1_zooms=(2.0, 2.0, 2.0)))
        assert caps.can_run_pvs is True
        assert any("T1w resolution" in w for w in caps.warnings)

    def test_missing_t1_disables_pvs(self, make_bids_subject):
        caps = validate_subject(make_bids_subject(with_t1=False))
        assert caps.can_run_pvs is False
        assert "No T1w data found" in caps.errors

    def test_missing_dwi_records_error(self, make_bids_subject):
        caps = validate_subject(make_bids_subject(with_dwi=False))
        assert caps.dwi.has_dwi is False
        assert caps.can_run_dti is False
        assert "No DWI data found" in caps.errors

    def test_missing_phase_encoding_warns(self, make_bids_subject):
        caps = validate_subject(make_bids_subject(pe_dir=None))
        assert caps.dwi.has_phase_encoding is False
        assert any("phase encoding" in w for w in caps.warnings)


class TestResultSerialization:
    def test_analysis_result_to_dict_auto_disabled(self):
        ar = AnalysisResult(status="auto_disabled", reason="Single-shell DWI",
                            outputs=[])
        assert ar.to_dict() == {
            "status": "auto_disabled",
            "reason": "Single-shell DWI",
            "outputs": [],
        }

    def test_subject_result_to_dict_without_capabilities(self):
        sr = SubjectResult(subject_id="sub-01", status="partial")
        sr.analyses["fwe"] = AnalysisResult(status="auto_disabled",
                                            reason="Single-shell DWI")
        sr.analyses["pvs"] = AnalysisResult(status="completed",
                                            outputs=["pvs_map.nii.gz"])
        sr.warnings.append("low res")
        d = sr.to_dict()
        assert d["status"] == "partial"
        assert d["analyses"]["fwe"]["status"] == "auto_disabled"
        assert d["analyses"]["pvs"]["outputs"] == ["pvs_map.nii.gz"]
        assert d["warnings"] == ["low res"]
        assert "capabilities" not in d

    def test_subject_result_to_dict_with_capabilities(self, make_bids_subject):
        caps = validate_subject(make_bids_subject())
        sr = SubjectResult(subject_id="sub-01", status="completed",
                           capabilities=caps)
        d = sr.to_dict()
        assert d["capabilities"]["num_shells"] == 2
        assert d["capabilities"]["shells"] == [0, 1000, 2000]
        assert d["capabilities"]["total_directions"] == 12
        assert d["capabilities"]["has_phase_encoding"] is True
        assert d["capabilities"]["t1_resolution_mm"] == [1.0, 1.0, 1.0]
