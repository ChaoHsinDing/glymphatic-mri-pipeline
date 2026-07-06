"""Back-compat shim. Dependency checking now lives in glym.doctor."""

from .doctor import (  # noqa: F401
    DependencyStatus,
    check_all_dependencies,
    print_dependency_report,
    run_doctor,
    run_check,
    install_deps,
)
