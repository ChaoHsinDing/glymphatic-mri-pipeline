"""Report generation for glym pipeline."""

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional

from .validate import SubjectResult
from glym import __version__


@dataclass
class PipelineReport:
    """Complete pipeline execution report."""
    generated: str = ""
    pipeline_version: str = __version__
    config_file: Optional[str] = None

    subjects_total: int = 0
    subjects_processed: int = 0
    subjects_failed: int = 0

    results: Dict[str, SubjectResult] = field(default_factory=dict)

    def __post_init__(self):
        if not self.generated:
            self.generated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def add_result(self, result: SubjectResult) -> None:
        """Add a subject result to the report."""
        self.results[result.subject_id] = result
        self.subjects_total = len(self.results)
        self.subjects_processed = sum(
            1 for r in self.results.values()
            if r.status in ("completed", "partial")
        )
        self.subjects_failed = sum(
            1 for r in self.results.values()
            if r.status == "failed"
        )

    def get_analysis_counts(self) -> Dict[str, Dict[str, int]]:
        """Get counts for each analysis type by status."""
        analyses = ["dti", "fwe", "tti", "alps", "pvs"]
        counts = {
            a: {"completed": 0, "auto_disabled": 0, "skipped": 0, "failed": 0}
            for a in analyses
        }

        for result in self.results.values():
            for analysis_name, analysis_result in result.analyses.items():
                if analysis_name in counts:
                    status = analysis_result.status
                    if status in counts[analysis_name]:
                        counts[analysis_name][status] += 1

        return counts

    def to_dict(self) -> dict:
        """Convert report to dictionary."""
        return {
            "pipeline_version": self.pipeline_version,
            "generated": self.generated,
            "config_file": self.config_file,
            "summary": {
                "subjects_total": self.subjects_total,
                "subjects_processed": self.subjects_processed,
                "subjects_failed": self.subjects_failed,
            },
            "subjects": {
                subject_id: result.to_dict()
                for subject_id, result in self.results.items()
            },
        }


def generate_text_report(report: PipelineReport) -> str:
    """Generate human-readable text report.

    Args:
        report: PipelineReport to format.

    Returns:
        Formatted text report.
    """
    lines = []
    sep = "=" * 80

    lines.append(sep)
    lines.append("GLYM PIPELINE REPORT")
    lines.append(f"Generated: {report.generated}")
    lines.append(sep)
    lines.append("")

    # Summary
    lines.append("SUMMARY")
    lines.append("-" * 7)
    lines.append(f"Subjects processed: {report.subjects_processed}")
    lines.append(f"Subjects with errors: {report.subjects_failed}")
    lines.append("")

    # Analysis counts
    counts = report.get_analysis_counts()
    lines.append("ANALYSES RUN")
    lines.append("-" * 12)

    # Header row
    header = f"{'':20} {'DTI':>7} {'FWE':>7} {'TTI':>7} {'ALPS':>7} {'PVS':>7}"
    lines.append(header)

    # Status rows
    for status in ["completed", "skipped", "auto_disabled", "failed"]:
        label = status.replace("_", " ").title() + ":"
        row = f"{label:20}"
        for analysis in ["dti", "fwe", "tti", "alps", "pvs"]:
            count = counts[analysis][status]
            row += f" {count:>7}"
        lines.append(row)

    lines.append("")

    # Per-subject details
    lines.append("PER-SUBJECT DETAILS")
    lines.append("-" * 19)

    for subject_id, result in sorted(report.results.items()):
        lines.append(f"{subject_id}:")

        completed = []
        disabled = []
        skipped = []
        failed = []

        for name, ar in result.analyses.items():
            if ar.status == "completed":
                completed.append(name.upper())
            elif ar.status == "auto_disabled":
                disabled.append((name.upper(), ar.reason or ""))
            elif ar.status == "skipped":
                skipped.append((name.upper(), ar.reason or ""))
            elif ar.status == "failed":
                failed.append((name.upper(), ar.reason or ""))

        if completed:
            lines.append(f"  ✓ {', '.join(completed)} completed")

        if disabled:
            reasons = set(r for _, r in disabled if r)
            names = [n for n, _ in disabled]
            reason_str = f" ({list(reasons)[0]})" if len(reasons) == 1 else ""
            lines.append(f"  ⊘ {', '.join(names)} auto-disabled{reason_str}")

        if skipped:
            reasons = set(r for _, r in skipped if r)
            names = [n for n, _ in skipped]
            reason_str = f" ({list(reasons)[0]})" if len(reasons) == 1 else ""
            lines.append(f"  ⊘ {', '.join(names)} skipped{reason_str}")

        if failed:
            for name, reason in failed:
                lines.append(f"  ✗ {name} failed: {reason}")

        if result.errors:
            for error in result.errors:
                lines.append(f"  ✗ Error: {error}")

        lines.append("")

    # Warnings section
    all_warnings = []
    for subject_id, result in sorted(report.results.items()):
        for warning in result.warnings:
            all_warnings.append(f"- {subject_id}: {warning}")

    if all_warnings:
        lines.append("WARNINGS")
        lines.append("-" * 8)
        for warning in all_warnings:
            lines.append(warning)
        lines.append("")

    lines.append(sep)

    return "\n".join(lines)


def save_reports(report: PipelineReport, output_dir: Path) -> tuple:
    """Save both text and JSON reports.

    Args:
        report: PipelineReport to save.
        output_dir: Directory to save reports.

    Returns:
        Tuple of (text_path, json_path).
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")

    # Save text report
    text_path = output_dir / f"glym_report_{timestamp}.txt"
    text_content = generate_text_report(report)
    text_path.write_text(text_content)

    # Save JSON report
    json_path = output_dir / f"glym_report_{timestamp}.json"
    json_content = json.dumps(report.to_dict(), indent=2)
    json_path.write_text(json_content)

    return text_path, json_path
