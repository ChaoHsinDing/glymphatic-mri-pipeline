"""Command-line interface for glym."""

import os
import sys
from pathlib import Path
from typing import Optional

import click

from . import __version__
from .config import load_config, ConfigError, GlymConfig
from .doctor import run_check
from .utils.logging import setup_logger, get_logger


@click.group()
@click.version_option(version=__version__, prog_name="glym")
def main():
    """glym - Unified neuroimaging pipeline for glymphatic analysis.

    Process T1w and DWI MRI data to generate PVS maps, FWE, TTI, and ALPS outputs.
    """
    pass


def init_config(bids_dir: str, out_path: Path) -> Path:
    """Write a ready-to-run config.json auto-filling discovered tool paths."""
    import json as _json
    from .setup_deps import discover_tool_paths

    discovered = discover_tool_paths()
    config = {"bids_dir": bids_dir}
    tool_paths = {}
    if discovered.get("freesurfer_home"):
        tool_paths["freesurfer_home"] = discovered["freesurfer_home"]
    if discovered.get("idio_home"):
        tool_paths["idio_home"] = discovered["idio_home"]
    if tool_paths:
        config["tool_paths"] = tool_paths
    out_path = Path(out_path)
    out_path.write_text(_json.dumps(config, indent=2) + "\n")
    return out_path


@main.command()
def check():
    """Check if all required dependencies are installed."""
    success = run_check()
    sys.exit(0 if success else 1)


@main.command()
@click.option("--json", "output_json", is_flag=True, help="Output a JSON dependency report")
def doctor(output_json: bool):
    """Detect dependencies and print install guidance."""
    from .doctor import check_all_dependencies, count_missing_required, run_doctor
    if output_json:
        import json as _json
        from dataclasses import asdict
        deps = check_all_dependencies()
        click.echo(_json.dumps([asdict(d) for d in deps], indent=2))
        sys.exit(0 if count_missing_required(deps) == 0 else 1)
    success = run_doctor()
    sys.exit(0 if success else 1)


@main.command("install-deps")
def install_deps_cmd():
    """Auto-install the auto-installable dependencies (conda/pip)."""
    from .doctor import check_all_dependencies, install_deps
    install_deps(check_all_dependencies())


@main.command()
@click.option("--cache-dir", "cache_dir", default=None, type=click.Path(),
              help="Directory for the downloaded iDIO install")
def setup(cache_dir: Optional[str]):
    """Fetch iDIO (set GLYM_IDIO_URL) and discover tool paths."""
    from .setup_deps import run_setup
    try:
        paths = run_setup(Path(cache_dir) if cache_dir else None)
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    click.echo("\nDiscovered tool paths:")
    for key, value in paths.items():
        click.echo(f"  {key}: {value}")


@main.command()
@click.option("-o", "--output", "out_path", default="config.json", type=click.Path(),
              help="Where to write the generated config")
@click.option("--bids-dir", "bids_dir", default=None, help="BIDS dataset directory")
def init(out_path: str, bids_dir: Optional[str]):
    """Generate a ready-to-run config (auto-fills discovered tool paths)."""
    if not bids_dir:
        bids_dir = click.prompt("BIDS dataset directory (bids_dir)")
    written = init_config(bids_dir, Path(out_path))
    click.echo(f"Wrote config: {written}")


@main.command()
@click.option("-c", "--config", "config_path", required=True, type=click.Path(exists=True),
              help="Path to config JSON file")
@click.option("--json", "output_json", is_flag=True, help="Output JSON only")
@click.option("--subjects", default=None, help="Comma-separated subject IDs to validate")
def validate(config_path: str, output_json: bool, subjects: Optional[str]):
    """Validate subjects and show compatibility matrix."""
    try:
        config = load_config(Path(config_path))

        from .validate import validate_all_subjects, print_compatibility_matrix
        import json as json_module

        # Parse subject filter
        subject_filter = None
        if subjects:
            subject_filter = [s.strip() for s in subjects.split(",")]

        # Run validation
        exclude = config.exclude_subjects or []
        if subject_filter:
            # Only validate specified subjects
            capabilities = []
            from .validate import validate_subject
            for subj in subject_filter:
                subj_path = config.bids_dir / subj
                if subj_path.exists():
                    capabilities.append(validate_subject(subj_path))
                else:
                    click.echo(f"Subject not found: {subj}", err=True)
        else:
            capabilities = validate_all_subjects(config.bids_dir, exclude)

        if output_json:
            # JSON output
            output = {
                "subjects": {
                    c.subject_id: {
                        "can_run_dti": c.can_run_dti,
                        "can_run_fwe": c.can_run_fwe,
                        "can_run_tti": c.can_run_tti,
                        "can_run_alps": c.can_run_alps,
                        "can_run_pvs": c.can_run_pvs,
                        "warnings": c.warnings,
                        "errors": c.errors,
                        "dwi": {
                            "has_dwi": c.dwi.has_dwi,
                            "num_shells": c.dwi.num_shells,
                            "shells": c.dwi.shells,
                            "total_directions": c.dwi.total_directions,
                        },
                        "t1": {
                            "has_t1": c.t1.has_t1,
                            "resolution_mm": list(c.t1.resolution_mm),
                        },
                    }
                    for c in capabilities
                }
            }
            click.echo(json_module.dumps(output, indent=2))
        else:
            # Human-readable output
            print_compatibility_matrix(capabilities)

    except ConfigError as e:
        click.echo(f"Configuration error: {e}", err=True)
        sys.exit(1)
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


@main.command()
@click.option("-c", "--config", "config_path", required=True, type=click.Path(exists=True),
              help="Path to config JSON file")
def convert(config_path: str):
    """Convert DICOM files to BIDS format."""
    try:
        config = load_config(Path(config_path))
        setup_logger(config.logs_dir)
        logger = get_logger()

        from .convert import run_convert
        run_convert(config)

    except ConfigError as e:
        click.echo(f"Configuration error: {e}", err=True)
        sys.exit(1)
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


@main.command()
@click.option("-c", "--config", "config_path", required=True, type=click.Path(exists=True),
              help="Path to config JSON file")
def preprocess(config_path: str):
    """Run preprocessing (iDIO steps 1-5 + FreeSurfer)."""
    try:
        config = load_config(Path(config_path))
        setup_logger(config.logs_dir)
        logger = get_logger()

        from .preprocess import run_preprocess
        run_preprocess(config)

    except ConfigError as e:
        click.echo(f"Configuration error: {e}", err=True)
        sys.exit(1)
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


@main.command("analyze-t1")
@click.option("-c", "--config", "config_path", required=True, type=click.Path(exists=True),
              help="Path to config JSON file")
def analyze_t1(config_path: str):
    """Run T1-based analyses (PVS mapping)."""
    try:
        config = load_config(Path(config_path))
        setup_logger(config.logs_dir)
        logger = get_logger()

        from .analyze_t1 import run_analyze_t1
        run_analyze_t1(config)

    except ConfigError as e:
        click.echo(f"Configuration error: {e}", err=True)
        sys.exit(1)
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


@main.command("analyze-dwi")
@click.option("-c", "--config", "config_path", required=True, type=click.Path(exists=True),
              help="Path to config JSON file")
@click.option("--modules", default=None,
              help="Comma-separated modules to run (fwe,tti,alps). Default: all enabled in config")
def analyze_dwi(config_path: str, modules: Optional[str]):
    """Run DWI-based analyses (FWE, TTI, ALPS)."""
    try:
        config = load_config(Path(config_path))
        setup_logger(config.logs_dir)
        logger = get_logger()

        # Parse modules override
        module_list = None
        if modules:
            module_list = [m.strip().lower() for m in modules.split(",")]

        from .analyze_dwi import run_analyze_dwi
        run_analyze_dwi(config, module_list)

    except ConfigError as e:
        click.echo(f"Configuration error: {e}", err=True)
        sys.exit(1)
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


@main.command()
@click.option("-c", "--config", "config_path", required=True, type=click.Path(exists=True),
              help="Path to config JSON file")
@click.option("--skip-convert", is_flag=True, help="Skip DICOM conversion step")
@click.option("--skip-preflight", is_flag=True,
              help="Skip the dependency/validate preflight gate")
def run(config_path: str, skip_convert: bool, skip_preflight: bool):
    """Run the full pipeline (convert -> preprocess -> analyze)."""
    try:
        config = load_config(Path(config_path))
        setup_logger(config.logs_dir)
        logger = get_logger()

        if not skip_preflight:
            # Surface a config-provided iDIO path to the env-based dependency
            # check so the gate does not false-fail when iDIO comes from config.
            if config.tool_paths.idio_home and Path(config.tool_paths.idio_home).exists():
                # Config is authoritative (matches get_idio_home's config-first order),
                # so overwrite any stale iDIO_HOME rather than setdefault.
                os.environ["iDIO_HOME"] = config.tool_paths.idio_home
            from .doctor import run_doctor
            if not run_doctor(required_only=True):
                click.echo(
                    "Preflight failed: required dependencies missing. "
                    "Run 'glym doctor' for details, or re-run with --skip-preflight.",
                    err=True,
                )
                sys.exit(1)
            from .validate import validate_all_subjects, print_compatibility_matrix
            capabilities = validate_all_subjects(config.bids_dir, config.exclude_subjects or [])
            print_compatibility_matrix(capabilities)

        from .report import PipelineReport, save_reports, generate_text_report

        logger.info("=" * 60)
        logger.info("Starting glym full pipeline")
        logger.info("=" * 60)

        # Initialize combined report
        final_report = PipelineReport(config_file=str(config_path))

        # Step 1: Convert (optional)
        if not skip_convert and config.dicom_dir:
            logger.info("\n[Step 1/4] Converting DICOM to BIDS...")
            from .convert import run_convert
            run_convert(config)
        else:
            logger.info("\n[Step 1/4] Skipping DICOM conversion")

        # Step 2: Preprocess
        logger.info("\n[Step 2/4] Running preprocessing...")
        from .preprocess import run_preprocess
        preprocess_report = run_preprocess(config)

        # Merge results
        for subject_id, result in preprocess_report.results.items():
            final_report.add_result(result)

        # Step 3: Analyze T1
        if config.analyze_t1.pvs.enabled:
            logger.info("\n[Step 3/4] Running T1 analysis (PVS)...")
            from .analyze_t1 import run_analyze_t1
            run_analyze_t1(config)
        else:
            logger.info("\n[Step 3/4] Skipping T1 analysis (disabled)")

        # Step 4: Analyze DWI
        dwi_enabled = (config.analyze_dwi.fwe.enabled or
                       config.analyze_dwi.tti.enabled or
                       config.analyze_dwi.alps.enabled)
        if dwi_enabled:
            logger.info("\n[Step 4/4] Running DWI analysis...")
            from .analyze_dwi import run_analyze_dwi
            dwi_report = run_analyze_dwi(config)

            # Merge DWI results into final report
            for subject_id, result in dwi_report.results.items():
                if subject_id in final_report.results:
                    # Merge analyses
                    final_report.results[subject_id].analyses.update(result.analyses)
                    final_report.results[subject_id].warnings.extend(result.warnings)
                    if (result.status == "partial"
                            and final_report.results[subject_id].status == "completed"):
                        final_report.results[subject_id].status = "partial"
                else:
                    final_report.add_result(result)
        else:
            logger.info("\n[Step 4/4] Skipping DWI analysis (disabled)")

        # Save final combined report
        text_path, json_path = save_reports(final_report, config.logs_dir)

        logger.info("\n" + "=" * 60)
        logger.info("Pipeline completed!")
        logger.info("=" * 60)

        # Print summary to console
        print("\n" + generate_text_report(final_report))

        logger.info(f"\nReports saved:")
        logger.info(f"  Text: {text_path}")
        logger.info(f"  JSON: {json_path}")

    except ConfigError as e:
        click.echo(f"Configuration error: {e}", err=True)
        sys.exit(1)
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
