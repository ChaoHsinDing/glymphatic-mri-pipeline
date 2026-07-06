"""Tests for glym.doctor dependency detection."""

from pathlib import Path

import glym.doctor as doctor
from glym.doctor import DependencyStatus, _check_python_package


def test_dependency_status_new_fields_default():
    s = DependencyStatus("x", "required", True)
    assert s.category == "required"
    assert s.found is True
    assert s.version is None
    assert s.path is None
    assert s.error is None
    assert s.install_url is None
    assert s.install_hint is None
    assert s.auto_installable is False


def test_check_python_package_present():
    # numpy is a hard runtime dep and is importable in the test env
    s = _check_python_package("numpy")
    assert s.name == "numpy"
    assert s.category == "required"
    assert s.found is True
    assert s.auto_installable is True
    assert s.install_hint == "pip install numpy"
    assert s.install_url == "https://pypi.org/project/numpy/"


def test_check_python_package_absent(monkeypatch):
    import importlib

    real_import = importlib.import_module

    def fake_import(name, *a, **k):
        if name == "definitely_not_a_real_pkg":
            raise ImportError("no module")
        return real_import(name, *a, **k)

    monkeypatch.setattr(doctor.importlib, "import_module", fake_import)
    s = _check_python_package("definitely_not_a_real_pkg")
    assert s.found is False
    assert s.category == "required"
    assert s.auto_installable is True
    assert s.error == "Python package not installed"


from glym.doctor import (
    check_dcm2niix, check_mrtrix3, check_ants, check_fsl, check_freesurfer,
)


def test_check_dcm2niix_found(monkeypatch):
    monkeypatch.setattr(doctor.shutil, "which", lambda c: "/usr/bin/dcm2niix")
    monkeypatch.setattr(doctor, "get_command_version", lambda *a, **k: "v1.0.20220720")
    s = check_dcm2niix()
    assert s.found is True
    assert s.version == "v1.0.20220720"   # first whitespace token of the banner
    assert s.category == "required"
    assert s.auto_installable is True
    assert s.install_hint == "conda install -c conda-forge dcm2niix"


def test_check_dcm2niix_missing(monkeypatch):
    monkeypatch.setattr(doctor.shutil, "which", lambda c: None)
    s = check_dcm2niix()
    assert s.found is False
    assert s.error == "Not found in PATH"
    assert s.install_url == "https://github.com/rordenlab/dcm2niix"


def test_check_fsl_no_fsldir(monkeypatch):
    monkeypatch.delenv("FSLDIR", raising=False)
    s = check_fsl()
    assert s.found is False
    assert s.category == "required"
    assert s.auto_installable is False
    assert s.error == "FSLDIR not set"


def test_check_fsl_found(monkeypatch):
    monkeypatch.setenv("FSLDIR", "/opt/fsl")
    monkeypatch.setattr(doctor.shutil, "which", lambda c: "/opt/fsl/bin/" + c)
    monkeypatch.setattr(doctor, "get_command_version", lambda *a, **k: "FLIRT version 6.0")
    s = check_fsl()
    assert s.found is True
    assert s.version == "6.0"
    assert s.path == "/opt/fsl"


def test_check_mrtrix3_missing_secondary_cmd(monkeypatch):
    monkeypatch.setattr(doctor.shutil, "which", lambda c: "/usr/bin/mrconvert" if c == "mrconvert" else None)
    s = check_mrtrix3()
    assert s.found is False
    assert "not found" in s.error
    assert s.auto_installable is True


def test_check_ants_found(monkeypatch):
    monkeypatch.setattr(doctor.shutil, "which", lambda c: "/opt/ants/bin/" + c)
    monkeypatch.setattr(doctor, "get_command_version", lambda *a, **k: "ANTs 2.4.3")
    s = check_ants()
    assert s.found is True
    assert s.version == "2.4.3"
    assert s.auto_installable is True


def test_check_freesurfer_no_home(monkeypatch):
    monkeypatch.delenv("FREESURFER_HOME", raising=False)
    s = check_freesurfer()
    assert s.found is False
    assert s.category == "required"
    assert s.auto_installable is False
    assert s.install_url == "https://surfer.nmr.mgh.harvard.edu/fswiki/DownloadAndInstall"


def test_check_freesurfer_found(monkeypatch, tmp_path):
    monkeypatch.setenv("FREESURFER_HOME", str(tmp_path))
    monkeypatch.setattr(doctor.shutil, "which",
                        lambda c: "/usr/local/freesurfer/bin/recon-all" if c == "recon-all" else None)
    monkeypatch.setattr(
        doctor, "get_command_version",
        lambda *a, **k: "freesurfer-linux-centos7_x86_64-7.3.2-20220804-6354275",
    )
    s = check_freesurfer()
    assert s.found is True
    assert s.version == "7.3.2"
    assert s.path == str(tmp_path)


def test_check_mrtrix3_found(monkeypatch):
    monkeypatch.setattr(doctor.shutil, "which", lambda c: "/usr/bin/" + c)
    monkeypatch.setattr(doctor, "get_command_version", lambda *a, **k: "== mrconvert 3.0.4 ==")
    s = check_mrtrix3()
    assert s.found is True
    assert s.version == "3.0.4"
    assert s.auto_installable is True


from glym.doctor import check_qit, check_cuda, check_matlab, check_all_dependencies


def test_check_idio_found_via_env(monkeypatch, tmp_path):
    from glym.doctor import check_idio
    (tmp_path / "Main.sh").write_text("#!/bin/bash\n")
    monkeypatch.setenv("iDIO_HOME", str(tmp_path))
    s = check_idio()
    assert s.name == "iDIO"
    assert s.category == "required"
    assert s.found is True
    assert s.path == str(tmp_path)


def test_check_idio_missing(monkeypatch, tmp_path):
    from glym.doctor import check_idio
    monkeypatch.delenv("iDIO_HOME", raising=False)
    monkeypatch.setenv("GLYM_CACHE_DIR", str(tmp_path / "empty-cache"))
    monkeypatch.setattr(doctor.Path, "home", classmethod(lambda cls: tmp_path / "nohome"))
    s = check_idio()
    assert s.category == "required"
    # /opt/iDIO is not present in the test environment
    if not (Path("/opt/iDIO") / "Main.sh").exists():
        assert s.found is False
        assert "iDIO" in (s.error or "")


def test_check_qit_optional_missing(monkeypatch):
    monkeypatch.setattr(doctor.shutil, "which", lambda c: None)
    s = check_qit()
    assert s.category == "optional"
    assert s.found is False
    assert s.auto_installable is False


def test_check_cuda_optional(monkeypatch):
    monkeypatch.setattr(doctor.shutil, "which", lambda c: "/usr/bin/nvidia-smi")
    s = check_cuda()
    assert s.name == "CUDA"
    assert s.category == "optional"
    assert s.found is True


def test_check_matlab_examples_class(monkeypatch):
    monkeypatch.setattr(doctor.shutil, "which", lambda c: None)
    s = check_matlab()
    assert s.category == "examples"
    assert s.found is False
    assert s.auto_installable is False


def test_check_all_dependencies_shape(monkeypatch):
    monkeypatch.setattr(doctor.shutil, "which", lambda c: None)
    monkeypatch.delenv("FSLDIR", raising=False)
    monkeypatch.delenv("FREESURFER_HOME", raising=False)
    deps = check_all_dependencies()
    by_name = {d.name: d for d in deps}
    # Python packages present + classified required
    for pkg in ("numpy", "scipy", "pandas", "click"):
        assert pkg in by_name
        assert by_name[pkg].category == "required"
    # tools present with the right classes
    assert by_name["dcm2niix"].category == "required"
    assert by_name["QIT"].category == "optional"
    assert by_name["CUDA"].category == "optional"
    assert by_name["MATLAB"].category == "examples"


from glym.doctor import print_dependency_report, run_doctor, run_check


def test_print_report_counts_only_required_missing(capsys):
    deps = [
        DependencyStatus("numpy", "required", True, version="1.26"),
        DependencyStatus("FSL", "required", False, error="FSLDIR not set",
                         install_url="u", install_hint="h"),
        DependencyStatus("QIT", "optional", False, error="Not found"),
    ]
    found, missing_required = print_dependency_report(deps)
    assert found == 1
    assert missing_required == 1  # QIT (optional) is NOT counted
    out = capsys.readouterr().out
    assert "FSL" in out and "QIT" in out


def test_run_doctor_required_only_ignores_optional(monkeypatch):
    def fake_all():
        return [
            DependencyStatus("numpy", "required", True),
            DependencyStatus("QIT", "optional", False),
        ]
    monkeypatch.setattr(doctor, "check_all_dependencies", fake_all)
    assert run_doctor(required_only=True) is True
    assert run_doctor(required_only=False) is True  # optional miss does not fail


def test_run_doctor_fails_on_missing_required(monkeypatch):
    def fake_all():
        return [DependencyStatus("FSL", "required", False, error="missing")]
    monkeypatch.setattr(doctor, "check_all_dependencies", fake_all)
    assert run_doctor() is False


def test_run_check_is_run_doctor(monkeypatch):
    monkeypatch.setattr(doctor, "check_all_dependencies",
                        lambda: [DependencyStatus("numpy", "required", True)])
    assert run_check() is True


from glym.doctor import install_deps


def test_install_deps_only_missing_auto_installable(monkeypatch):
    calls = []
    monkeypatch.setattr(doctor, "run_command", lambda cmd, **k: calls.append(cmd))
    deps = [
        DependencyStatus("numpy", "required", True, auto_installable=True,
                         install_hint="pip install numpy"),           # found -> skip
        DependencyStatus("dcm2niix", "required", False, auto_installable=True,
                         install_hint="conda install -c conda-forge dcm2niix"),  # install
        DependencyStatus("FSL", "required", False, auto_installable=False,
                         install_hint="python fslinstaller.py"),      # not auto -> skip
    ]
    install_deps(deps)
    assert calls == ["conda install -c conda-forge dcm2niix"]


def test_install_deps_nothing_to_do(monkeypatch, capsys):
    monkeypatch.setattr(doctor, "run_command", lambda *a, **k: (_ for _ in ()).throw(AssertionError()))
    install_deps([DependencyStatus("numpy", "required", True, auto_installable=True)])
    assert "Nothing to auto-install" in capsys.readouterr().out


def test_check_shim_reexports():
    import glym.check as check
    from glym import doctor as d
    assert check.run_check is d.run_check
    assert check.run_doctor is d.run_doctor
    assert check.DependencyStatus is d.DependencyStatus
    assert check.check_all_dependencies is d.check_all_dependencies
    assert check.install_deps is d.install_deps
