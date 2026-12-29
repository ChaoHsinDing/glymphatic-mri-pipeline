"""CLI command tests for glym (all external detection mocked)."""

import json

from click.testing import CliRunner

import glym.doctor as doctor
from glym.cli import main
from glym.doctor import DependencyStatus


def test_doctor_command_success(monkeypatch):
    monkeypatch.setattr(doctor, "check_all_dependencies",
                        lambda: [DependencyStatus("numpy", "required", True)])
    result = CliRunner().invoke(main, ["doctor"])
    assert result.exit_code == 0


def test_doctor_command_missing_required_exits_nonzero(monkeypatch):
    monkeypatch.setattr(doctor, "check_all_dependencies",
                        lambda: [DependencyStatus("FSL", "required", False, error="missing")])
    result = CliRunner().invoke(main, ["doctor"])
    assert result.exit_code == 1


def test_doctor_command_json(monkeypatch):
    monkeypatch.setattr(doctor, "check_all_dependencies",
                        lambda: [DependencyStatus("QIT", "optional", False, error="x")])
    result = CliRunner().invoke(main, ["doctor", "--json"])
    assert result.exit_code == 0  # only optional missing
    payload = json.loads(result.output)
    assert payload[0]["name"] == "QIT"
    assert payload[0]["category"] == "optional"


def test_install_deps_command(monkeypatch):
    captured = {}
    monkeypatch.setattr(doctor, "check_all_dependencies",
                        lambda: [DependencyStatus("dcm2niix", "required", False,
                                                  auto_installable=True,
                                                  install_hint="conda install dcm2niix")])
    monkeypatch.setattr(doctor, "install_deps", lambda deps: captured.setdefault("deps", deps))
    result = CliRunner().invoke(main, ["install-deps"])
    assert result.exit_code == 0
    assert captured["deps"][0].name == "dcm2niix"


import glym.setup_deps as setup_deps


def test_setup_command(monkeypatch, tmp_path):
    seen = {}

    def fake_run_setup(cache_dir=None):
        seen["cache_dir"] = cache_dir
        return {"idio_home": "/cache/vendor/iDIO", "fsldir": "/opt/fsl",
                "freesurfer_home": None, "qit": None, "dcm2niix": None}

    monkeypatch.setattr(setup_deps, "run_setup", fake_run_setup)
    result = CliRunner().invoke(main, ["setup", "--cache-dir", str(tmp_path)])
    assert result.exit_code == 0
    assert seen["cache_dir"] == tmp_path
    assert "idio_home" in result.output


from pathlib import Path

from glym.cli import init_config


def test_init_config_writes_bids_and_tool_paths(monkeypatch, tmp_path):
    monkeypatch.setattr(setup_deps, "discover_tool_paths",
                        lambda: {"freesurfer_home": "/opt/fs", "idio_home": "/cache/iDIO",
                                 "fsldir": "/opt/fsl", "qit": None, "dcm2niix": None})
    out = tmp_path / "config.json"
    written = init_config("/data/bids", out)
    assert written == out
    data = json.loads(out.read_text())
    assert data["bids_dir"] == "/data/bids"
    assert data["tool_paths"]["freesurfer_home"] == "/opt/fs"
    assert data["tool_paths"]["idio_home"] == "/cache/iDIO"


def test_init_config_omits_absent_tool_paths(monkeypatch, tmp_path):
    monkeypatch.setattr(setup_deps, "discover_tool_paths",
                        lambda: {"freesurfer_home": None, "idio_home": None,
                                 "fsldir": None, "qit": None, "dcm2niix": None})
    out = tmp_path / "c.json"
    init_config("/data/bids", out)
    data = json.loads(out.read_text())
    assert data == {"bids_dir": "/data/bids"}


def test_init_command(monkeypatch, tmp_path):
    monkeypatch.setattr(setup_deps, "discover_tool_paths",
                        lambda: {"freesurfer_home": None, "idio_home": None,
                                 "fsldir": None, "qit": None, "dcm2niix": None})
    out = tmp_path / "config.json"
    result = CliRunner().invoke(main, ["init", "--bids-dir", "/data/bids", "-o", str(out)])
    assert result.exit_code == 0
    assert json.loads(out.read_text())["bids_dir"] == "/data/bids"


import glym.preprocess as preprocess_mod
import glym.validate as validate_mod


def _write_config(tmp_path):
    bids = tmp_path / "bids"
    bids.mkdir()
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"bids_dir": str(bids)}))
    return cfg


def test_run_preflight_aborts_on_missing_required(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path)
    monkeypatch.setattr(doctor, "run_doctor", lambda required_only=False: False)
    result = CliRunner().invoke(main, ["run", "-c", str(cfg), "--skip-convert"])
    assert result.exit_code == 1
    assert "Preflight failed" in result.output


def test_run_skip_preflight_bypasses_doctor(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path)

    def must_not_run(*a, **k):
        raise AssertionError("run_doctor must not run under --skip-preflight")

    monkeypatch.setattr(doctor, "run_doctor", must_not_run)
    monkeypatch.setattr(validate_mod, "validate_all_subjects",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("validate skipped")))

    def sentinel(config):
        raise RuntimeError("reached-preprocess")

    monkeypatch.setattr(preprocess_mod, "run_preprocess", sentinel)
    result = CliRunner().invoke(main, ["run", "-c", str(cfg), "--skip-convert", "--skip-preflight"])
    assert "reached-preprocess" in result.output
    assert "must not run" not in result.output


def test_run_reports_subject_with_failed_alps_as_partial(monkeypatch, tmp_path):
    import glym.analyze_dwi as analyze_dwi_mod
    import glym.analyze_t1 as analyze_t1_mod
    from glym.report import PipelineReport
    from glym.validate import AnalysisResult, SubjectResult

    def report(result):
        out = PipelineReport()
        out.add_result(result)
        return out

    cfg = _write_config(tmp_path)
    failed = {"alps": AnalysisResult("failed", "Tensor file not found")}
    monkeypatch.setattr(preprocess_mod, "run_preprocess",
                        lambda config: report(SubjectResult("sub-01", "completed")))
    monkeypatch.setattr(analyze_t1_mod, "run_analyze_t1", lambda config: None)
    monkeypatch.setattr(analyze_dwi_mod, "run_analyze_dwi",
                        lambda config: report(SubjectResult("sub-01", "partial", analyses=failed)))
    result = CliRunner().invoke(main, ["run", "-c", str(cfg), "--skip-convert", "--skip-preflight"])
    assert result.exit_code == 0, result.output
    assert "ALPS failed: Tensor file not found" in result.output
    saved = json.loads(next((tmp_path / "bids").rglob("glym_report_*.json")).read_text())
    assert saved["subjects"]["sub-01"]["status"] == "partial"


def test_run_preflight_pass_runs_validate(monkeypatch, tmp_path):
    cfg = _write_config(tmp_path)
    validated = {}
    monkeypatch.setattr(doctor, "run_doctor", lambda required_only=False: True)

    def fake_validate(bids_dir, exclude):
        validated["called"] = True
        return []  # SubjectCapabilities list; empty is fine for this preflight test

    monkeypatch.setattr(validate_mod, "validate_all_subjects", fake_validate)
    monkeypatch.setattr(preprocess_mod, "run_preprocess",
                        lambda config: (_ for _ in ()).throw(RuntimeError("stop-after-preflight")))
    result = CliRunner().invoke(main, ["run", "-c", str(cfg), "--skip-convert"])
    assert validated.get("called") is True
    assert "stop-after-preflight" in result.output
