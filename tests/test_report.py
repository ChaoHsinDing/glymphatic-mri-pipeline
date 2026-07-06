"""Retrofit tests for glym.report aggregation and rendering."""

import json

import glym
from glym.report import PipelineReport, generate_text_report, save_reports
from glym.validate import AnalysisResult, SubjectResult


def _result(subject_id, status, analyses):
    sr = SubjectResult(subject_id=subject_id, status=status)
    for name, (ast, reason) in analyses.items():
        sr.analyses[name] = AnalysisResult(status=ast, reason=reason)
    return sr


def test_add_result_updates_counts():
    report = PipelineReport()
    report.add_result(_result("sub-01", "completed", {"pvs": ("completed", None)}))
    report.add_result(_result("sub-02", "partial",
                              {"fwe": ("auto_disabled", "Single-shell")}))
    report.add_result(_result("sub-03", "failed", {}))
    assert report.subjects_total == 3
    assert report.subjects_processed == 2   # completed + partial
    assert report.subjects_failed == 1


def test_add_result_replaces_same_subject():
    report = PipelineReport()
    report.add_result(_result("sub-01", "failed", {}))
    report.add_result(_result("sub-01", "completed", {}))
    assert report.subjects_total == 1
    assert report.subjects_failed == 0
    assert report.subjects_processed == 1


def test_get_analysis_counts():
    report = PipelineReport()
    report.add_result(_result("sub-01", "completed",
                              {"pvs": ("completed", None),
                               "fwe": ("completed", None)}))
    report.add_result(_result("sub-02", "partial",
                              {"fwe": ("auto_disabled", "Single-shell"),
                               "tti": ("auto_disabled", "Single-shell"),
                               "alps": ("failed", "eddy crashed")}))
    counts = report.get_analysis_counts()
    assert counts["pvs"]["completed"] == 1
    assert counts["fwe"]["completed"] == 1
    assert counts["fwe"]["auto_disabled"] == 1
    assert counts["tti"]["auto_disabled"] == 1
    assert counts["alps"]["failed"] == 1
    assert counts["dti"] == {"completed": 0, "auto_disabled": 0,
                             "skipped": 0, "failed": 0}


def test_to_dict_structure():
    report = PipelineReport(config_file="config.json")
    report.add_result(_result("sub-01", "completed", {"pvs": ("completed", None)}))
    d = report.to_dict()
    assert d["config_file"] == "config.json"
    assert d["summary"] == {"subjects_total": 1, "subjects_processed": 1,
                            "subjects_failed": 0}
    assert d["subjects"]["sub-01"]["status"] == "completed"
    assert d["subjects"]["sub-01"]["analyses"]["pvs"]["status"] == "completed"
    assert "generated" in d
    assert "pipeline_version" in d


def test_generate_text_report_contains_key_sections():
    report = PipelineReport()
    report.add_result(_result("sub-01", "completed",
                              {"pvs": ("completed", None),
                               "fwe": ("auto_disabled", "Single-shell DWI")}))
    text = generate_text_report(report)
    assert "GLYM PIPELINE REPORT" in text
    assert "SUMMARY" in text
    assert "ANALYSES RUN" in text
    assert "PER-SUBJECT DETAILS" in text
    assert "sub-01" in text
    assert "PVS completed" in text
    assert "FWE auto-disabled" in text


def test_save_reports_writes_text_and_json(tmp_path):
    report = PipelineReport()
    report.add_result(_result("sub-01", "completed", {"pvs": ("completed", None)}))
    text_path, json_path = save_reports(report, tmp_path / "out")
    assert text_path.exists()
    assert json_path.exists()
    assert text_path.suffix == ".txt"
    assert json_path.suffix == ".json"
    data = json.loads(json_path.read_text())
    assert data["summary"]["subjects_total"] == 1
    assert data["subjects"]["sub-01"]["status"] == "completed"
    assert "GLYM PIPELINE REPORT" in text_path.read_text()


def test_pipeline_version_matches_package_version():
    # Guards the version drift called out in the release spec (section 8):
    # report.PipelineReport.pipeline_version must track glym.__version__.
    # Plan 1 reconciles the two before Plan 5 runs (execution order 1 -> 5).
    assert PipelineReport().pipeline_version == glym.__version__
