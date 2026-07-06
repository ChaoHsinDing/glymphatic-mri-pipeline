"""Dependency detection and install guidance for glym (supersedes check.py).

Every dependency is reported as a DependencyStatus. Categories:
  'required'  -> pipeline cannot run without it.
  'optional'  -> enables extra features (QIT for TTI/Frangi, CUDA for GPU eddy).
  'examples'  -> only needed for examples/ (MATLAB full PVSMapping).
auto_installable == True means `glym install-deps` can install it via conda/pip.
"""

import importlib
import os
import re
import shutil
from dataclasses import dataclass
from importlib.metadata import version as _dist_version, PackageNotFoundError
from pathlib import Path
from typing import Optional, List, Tuple

from .utils.subprocess import get_command_version, run_command


def _first_numeric_token(version: str) -> str:
    """Return the first whitespace-delimited token that starts with a digit.

    Falls back to the original string if no such token exists.
    """
    for part in version.split():
        if part and part[0].isdigit():
            return part
    return version


@dataclass
class DependencyStatus:
    """Detection result + install guidance for one dependency."""
    name: str
    category: str            # 'required' | 'optional' | 'examples'
    found: bool
    version: Optional[str] = None
    path: Optional[str] = None
    error: Optional[str] = None
    install_url: Optional[str] = None
    install_hint: Optional[str] = None   # copy-pasteable command
    auto_installable: bool = False


def _check_python_package(name: str) -> DependencyStatus:
    """Detect an importable Python package (required, pip-installable)."""
    url = "https://pypi.org/project/%s/" % name
    hint = "pip install %s" % name
    try:
        mod = importlib.import_module(name)
        try:
            version = _dist_version(name)
        except PackageNotFoundError:
            version = getattr(mod, "__version__", "unknown")
        return DependencyStatus(
            name, "required", True, version=version,
            install_url=url, install_hint=hint, auto_installable=True,
        )
    except ImportError:
        return DependencyStatus(
            name, "required", False, error="Python package not installed",
            install_url=url, install_hint=hint, auto_installable=True,
        )


def check_dcm2niix() -> DependencyStatus:
    url = "https://github.com/rordenlab/dcm2niix"
    hint = "conda install -c conda-forge dcm2niix"
    path = shutil.which("dcm2niix")
    if path:
        version = get_command_version("dcm2niix", "--version")
        if version:
            version = version.split()[0]
        return DependencyStatus("dcm2niix", "required", True, version=version, path=path,
                                install_url=url, install_hint=hint, auto_installable=True)
    return DependencyStatus("dcm2niix", "required", False, error="Not found in PATH",
                            install_url=url, install_hint=hint, auto_installable=True)


def check_mrtrix3() -> DependencyStatus:
    url = "https://www.mrtrix.org/"
    hint = "conda install -c mrtrix3 mrtrix3"
    path = shutil.which("mrconvert")
    if not path:
        return DependencyStatus("MRtrix3", "required", False, error="Not found in PATH",
                                install_url=url, install_hint=hint, auto_installable=True)
    for cmd in ["dwidenoise", "mrdegibbs", "mrinfo", "5ttgen"]:
        if not shutil.which(cmd):
            return DependencyStatus("MRtrix3", "required", False, error=f"{cmd} not found",
                                    install_url=url, install_hint=hint, auto_installable=True)
    version = get_command_version("mrconvert", "--version")
    if version:
        version = _first_numeric_token(version)
    return DependencyStatus("MRtrix3", "required", True, version=version,
                            path=str(Path(path).parent),
                            install_url=url, install_hint=hint, auto_installable=True)


def check_ants() -> DependencyStatus:
    url = "https://github.com/ANTsX/ANTs"
    hint = "conda install -c conda-forge ants"
    path = shutil.which("N4BiasFieldCorrection")
    if not path:
        return DependencyStatus("ANTs", "required", False, error="Not found in PATH",
                                install_url=url, install_hint=hint, auto_installable=True)
    for cmd in ["antsRegistration", "antsApplyTransforms", "antsRegistrationSyNQuick.sh"]:
        if not shutil.which(cmd):
            return DependencyStatus("ANTs", "required", False, error=f"{cmd} not found",
                                    install_url=url, install_hint=hint, auto_installable=True)
    version = get_command_version("antsRegistration", "--version")
    if version:
        version = _first_numeric_token(version)
    return DependencyStatus("ANTs", "required", True, version=version,
                            path=str(Path(path).parent),
                            install_url=url, install_hint=hint, auto_installable=True)


def check_fsl() -> DependencyStatus:
    url = "https://fsl.fmrib.ox.ac.uk/fsl/fslwiki/FslInstallation"
    hint = "python fslinstaller.py"
    fsldir = os.environ.get("FSLDIR")
    if not fsldir:
        return DependencyStatus("FSL", "required", False, error="FSLDIR not set",
                                install_url=url, install_hint=hint, auto_installable=False)
    for cmd in ["flirt", "eddy", "topup", "bet", "fslmaths", "dtifit"]:
        if not shutil.which(cmd):
            return DependencyStatus("FSL", "required", False, error=f"{cmd} not found",
                                    install_url=url, install_hint=hint, auto_installable=False)
    version = get_command_version("flirt", "-version")
    if version:
        parts = version.split()
        version = parts[-1] if parts else None
    return DependencyStatus("FSL", "required", True, version=version, path=fsldir,
                            install_url=url, install_hint=hint, auto_installable=False)


def check_freesurfer() -> DependencyStatus:
    url = "https://surfer.nmr.mgh.harvard.edu/fswiki/DownloadAndInstall"
    hint = "Download the installer + a free license.txt from the URL"
    fs_home = os.environ.get("FREESURFER_HOME")
    if not fs_home:
        return DependencyStatus("FreeSurfer", "required", False, error="FREESURFER_HOME not set",
                                install_url=url, install_hint=hint, auto_installable=False)
    if not Path(fs_home).exists():
        return DependencyStatus("FreeSurfer", "required", False,
                                error=f"FREESURFER_HOME does not exist: {fs_home}",
                                install_url=url, install_hint=hint, auto_installable=False)
    if not shutil.which("recon-all"):
        return DependencyStatus("FreeSurfer", "required", False, error="recon-all not found in PATH",
                                install_url=url, install_hint=hint, auto_installable=False)
    version = get_command_version("recon-all", "--version")
    if version:
        m = re.search(r"\d+\.\d+(?:\.\d+)?", version)
        version = m.group(0) if m else version
    return DependencyStatus("FreeSurfer", "required", True, version=version, path=fs_home,
                            install_url=url, install_hint=hint, auto_installable=False)


def check_qit() -> DependencyStatus:
    url = "https://cabeen.io/qitwiki/"
    hint = "Download QIT from https://cabeen.io/qitwiki/ and add its bin/ to PATH"
    path = shutil.which("qit")
    if not path:
        return DependencyStatus("QIT", "optional", False, error="Not found in PATH",
                                install_url=url, install_hint=hint, auto_installable=False)
    return DependencyStatus("QIT", "optional", True, version="found",
                            path=str(Path(path).parent),
                            install_url=url, install_hint=hint, auto_installable=False)


def check_cuda() -> DependencyStatus:
    url = "https://developer.nvidia.com/cuda-downloads"
    hint = "Install an NVIDIA driver + CUDA toolkit (enables GPU eddy)"
    path = shutil.which("nvidia-smi")
    if not path:
        return DependencyStatus("CUDA", "optional", False, error="nvidia-smi not found",
                                install_url=url, install_hint=hint, auto_installable=False)
    return DependencyStatus("CUDA", "optional", True, version="found", path=path,
                            install_url=url, install_hint=hint, auto_installable=False)


def check_idio() -> DependencyStatus:
    """Detect the iDIO bash preprocessing pipeline (env iDIO_HOME / setup cache / common dirs).

    iDIO is required for the preprocess stage. It is fetched by ``glym setup`` (it
    carries no redistributable upstream license, so it is not committed here).
    """
    url = "https://github.com/iDIO4dMRI/iDIO"
    hint = "Run 'glym setup' (set GLYM_IDIO_URL) or set iDIO_HOME / tool_paths.idio_home"
    from .setup_deps import _discover_idio_home
    idio = _discover_idio_home()
    if idio is None:
        for candidate in (Path.home() / "iDIO-master", Path("/opt/iDIO")):
            if (candidate / "Main.sh").exists():
                idio = candidate
                break
    if idio is not None:
        return DependencyStatus("iDIO", "required", True, version="found", path=str(idio),
                                install_url=url, install_hint=hint, auto_installable=False)
    return DependencyStatus("iDIO", "required", False,
                            error="iDIO not found (iDIO_HOME unset, not in setup cache)",
                            install_url=url, install_hint=hint, auto_installable=False)


def check_matlab() -> DependencyStatus:
    url = "https://www.mathworks.com/products/matlab.html"
    hint = "Install MATLAB (needed only for examples/ full PVSMapping toolbox)"
    path = shutil.which("matlab")
    if not path:
        return DependencyStatus("MATLAB", "examples", False, error="matlab not found in PATH",
                                install_url=url, install_hint=hint, auto_installable=False)
    return DependencyStatus("MATLAB", "examples", True, version="found", path=path,
                            install_url=url, install_hint=hint, auto_installable=False)


def check_all_dependencies() -> List[DependencyStatus]:
    """Detect every dependency: required Python pkgs + tools, optional, examples."""
    return [
        _check_python_package("numpy"),
        _check_python_package("scipy"),
        _check_python_package("pandas"),
        _check_python_package("click"),
        _check_python_package("nibabel"),
        _check_python_package("dipy"),
        check_dcm2niix(),
        check_mrtrix3(),
        check_ants(),
        check_fsl(),
        check_freesurfer(),
        check_idio(),
        check_qit(),
        check_cuda(),
        check_matlab(),
    ]


def count_missing_required(deps: List[DependencyStatus]) -> int:
    """Number of ``required`` dependencies that were not found."""
    return sum(1 for d in deps if d.category == "required" and not d.found)


def print_dependency_report(deps: List[DependencyStatus]) -> Tuple[int, int]:
    """Print a formatted report. Returns (found_count, missing_required_count)."""
    print("\nChecking dependencies...\n")
    found = 0
    missing_required = 0
    for dep in deps:
        if dep.found:
            mark = "\033[92m[✓]\033[0m"
            print(f"{mark} {dep.name:<12} {dep.category:<9} {dep.version or 'found'}")
            found += 1
            continue
        mark = "\033[91m[✗]\033[0m" if dep.category == "required" else "\033[93m[–]\033[0m"
        print(f"{mark} {dep.name:<12} {dep.category:<9} NOT FOUND")
        if dep.error:
            print(f"    Error:   {dep.error}")
        if dep.install_hint:
            print(f"    Install: {dep.install_hint}")
        if dep.install_url:
            print(f"    Docs:    {dep.install_url}")
        if dep.category == "required":
            missing_required += 1
    print()
    if missing_required > 0:
        print(f"\033[91m{missing_required} required dependencies missing. "
              f"Fix before running the pipeline.\033[0m")
    else:
        print("\033[92mAll required dependencies satisfied.\033[0m")
    return found, missing_required


def run_doctor(required_only: bool = False) -> bool:
    """Detect + report dependencies. True iff all required are satisfied."""
    deps = check_all_dependencies()
    if required_only:
        deps = [d for d in deps if d.category == "required"]
    _found, missing_required = print_dependency_report(deps)
    return missing_required == 0


def run_check() -> bool:
    """Back-compat alias for run_doctor()."""
    return run_doctor()


def install_deps(deps: List[DependencyStatus]) -> None:
    """Auto-install the missing, auto_installable dependencies via conda/pip."""
    targets = [d for d in deps if d.auto_installable and not d.found and d.install_hint]
    if not targets:
        print("Nothing to auto-install; all auto-installable dependencies are present.")
        return
    for dep in targets:
        print(f"Installing {dep.name}: {dep.install_hint}")
        run_command(dep.install_hint, check=False)
