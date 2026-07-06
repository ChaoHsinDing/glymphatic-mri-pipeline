#!/usr/bin/env python3
"""Parallel BIDS conversion — runs convert_to_bids.process_subject_session
across all subjects using a thread pool.

Usage:
    python3 parallel_convert.py [-c config.example-study.json] [--workers N] [--cohort NAME]
"""

import sys
import argparse
import logging
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))
import convert_to_bids as c2b
import pandas as pd


def main() -> int:
    parser = argparse.ArgumentParser(description="Parallel DICOM to BIDS conversion")
    parser.add_argument("-c", "--config", default=None,
                        help="Study config JSON (default: config.example-study.json)")
    parser.add_argument("--workers", type=int, default=4,
                        help="Number of parallel dcm2niix workers (default 4)")
    parser.add_argument("--cohort", default=None,
                        help="Only process this cohort (name from config 'cohorts')")
    args = parser.parse_args()

    c2b.configure(args.config)

    c2b.LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = c2b.LOG_DIR / f"parallel_convert_{ts}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)],
    )
    logger = logging.getLogger()

    cohorts_to_run = {k: v for k, v in c2b.COHORTS.items()
                      if args.cohort is None or k == args.cohort}

    work = []
    for cohort_name, cfg in cohorts_to_run.items():
        bids_cohort_dir = c2b.BIDS_DIR / cohort_name
        for sub_id, ses_id, raw_dir in c2b.enumerate_sessions(cohort_name, cfg):
            bids_sub_ses = bids_cohort_dir / sub_id / ses_id
            if bids_sub_ses.exists() and any(bids_sub_ses.rglob("*.nii.gz")):
                continue  # already done
            work.append((cohort_name, sub_id, ses_id, raw_dir, bids_cohort_dir))

    logger.info(f"Found {len(work)} sessions to convert with {args.workers} workers")

    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(c2b.process_subject_session, cn, sid, ses, rd, bd, logger): (cn, sid, ses)
            for cn, sid, ses, rd, bd in work
        }
        for fut in as_completed(futures):
            cn, sid, ses = futures[fut]
            try:
                rows.append(fut.result())
                logger.info(f"Done: {cn}/{sid}/{ses}")
            except Exception as e:
                logger.error(f"Failed: {cn}/{sid}/{ses}: {e}")
                rows.append({"cohort": cn, "subject_id": sid, "session_id": ses, "error": str(e)})

    if rows:
        df = pd.DataFrame(rows)
        out = c2b.RESULTS_DIR / f"partial_summary_{ts}.xlsx"
        df.to_excel(out, index=False)
        logger.info(f"Partial summary: {out}")

    logger.info("Done — run generate_excel.py for full summary.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
