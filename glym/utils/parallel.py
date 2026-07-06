"""Parallel processing utilities."""

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, List, Any, Dict, Optional

from .logging import get_logger


def calculate_threads(cores_total: int, parallel_subjects: int) -> int:
    """Calculate threads per subject based on available cores.

    Args:
        cores_total: Total CPU cores available.
        parallel_subjects: Number of subjects to process in parallel.

    Returns:
        Number of threads to allocate per subject.
    """
    return max(1, cores_total // parallel_subjects)


def get_cpu_count() -> int:
    """Get the number of available CPU cores."""
    return os.cpu_count() or 1


def parallel_subjects(
    subjects: List[Path],
    process_func: Callable[[Path, int], Any],
    cores_total: int,
    max_parallel: Optional[int] = None,
    stop_on_error: bool = True
) -> Dict[str, Any]:
    """Process multiple subjects in parallel.

    Args:
        subjects: List of subject directories to process.
        process_func: Function to call for each subject.
                      Signature: (subject_path, threads) -> result
        cores_total: Total CPU cores available.
        max_parallel: Maximum subjects to process in parallel.
        stop_on_error: If True, stop all processing on first error.

    Returns:
        Dict mapping subject names to results or errors.
    """
    logger = get_logger()

    if not subjects:
        logger.warning("No subjects to process")
        return {}

    # Calculate parallelism
    n_parallel = min(len(subjects), max_parallel or len(subjects))
    threads_per_subject = calculate_threads(cores_total, n_parallel)

    logger.info(f"Processing {len(subjects)} subjects")
    logger.info(f"  Parallel subjects: {n_parallel}")
    logger.info(f"  Threads per subject: {threads_per_subject}")

    results = {}

    # Sequential processing if only 1 subject or 1 parallel
    if n_parallel == 1:
        for subject in subjects:
            subject_name = subject.name
            logger.info(f"Processing {subject_name}")
            try:
                results[subject_name] = process_func(subject, threads_per_subject)
            except Exception as e:
                logger.error(f"Failed processing {subject_name}: {e}")
                if stop_on_error:
                    raise
                results[subject_name] = {"error": str(e)}
        return results

    # Parallel processing
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=n_parallel) as executor:
        future_to_subject = {
            executor.submit(process_func, subject, threads_per_subject): subject
            for subject in subjects
        }

        for future in as_completed(future_to_subject):
            subject = future_to_subject[future]
            subject_name = subject.name

            try:
                results[subject_name] = future.result()
                logger.info(f"Completed {subject_name}")
            except Exception as e:
                logger.error(f"Failed processing {subject_name}: {e}")
                if stop_on_error:
                    # Cancel remaining futures
                    for f in future_to_subject:
                        f.cancel()
                    raise
                results[subject_name] = {"error": str(e)}

    return results


def find_bids_subjects(
    bids_dir: Path,
    exclude_patterns: Optional[List[str]] = None
) -> List[Path]:
    """Find all subject directories in a BIDS dataset.

    Args:
        bids_dir: Path to BIDS dataset root.
        exclude_patterns: Patterns to exclude (e.g., ["sub-003", "sub-bad*"]).

    Returns:
        List of subject directory paths.
    """
    import fnmatch

    bids_dir = Path(bids_dir)
    subjects = sorted(bids_dir.glob("sub-*"))

    # Filter to directories only
    subjects = [s for s in subjects if s.is_dir()]

    # Apply exclusions
    if exclude_patterns:
        def should_exclude(subject: Path) -> bool:
            name = subject.name
            return any(fnmatch.fnmatch(name, pattern) for pattern in exclude_patterns)

        subjects = [s for s in subjects if not should_exclude(s)]

    return subjects
