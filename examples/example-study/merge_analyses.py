#!/usr/bin/env python3
"""Merge per-cohort analyses_summary.xlsx files into one workbook.

Run after analyze_study.py completes for each cohort.

Usage:
    python3 merge_analyses.py --bids-root /path/to/BIDS \
        [--cohorts "example-study cohort-longitudinal"] [--out merged.xlsx]
"""

import argparse
from pathlib import Path
import pandas as pd


def main() -> int:
    ap = argparse.ArgumentParser(description="Merge per-cohort analyses summaries")
    ap.add_argument("--bids-root", required=True, type=Path,
                    help="Root dir containing <cohort>/derivatives/glym/analyses_summary.xlsx")
    ap.add_argument("--cohorts", default="example-study",
                    help="Space-separated cohort names (default: example-study)")
    ap.add_argument("--out", default=None, type=Path,
                    help="Output xlsx (default: <bids-root parent>/analyses_summary_glym.xlsx)")
    args = ap.parse_args()

    cohorts = args.cohorts.split()
    frames = []
    for cohort in cohorts:
        xlsx = args.bids_root / cohort / "derivatives" / "glym" / "analyses_summary.xlsx"
        if not xlsx.exists():
            print(f"[skip] {cohort}: no analyses_summary.xlsx yet")
            continue
        df = pd.read_excel(xlsx)
        df.insert(0, "cohort", cohort)
        frames.append(df)
        print(f"[ok]   {cohort}: {len(df)} rows")

    if not frames:
        print("No data found — nothing to merge.")
        return 0

    merged = pd.concat(frames, ignore_index=True)
    merged = merged.sort_values(["cohort", "subject_id", "session_id"])

    out = args.out or (args.bids_root.parent / "analyses_summary_glym.xlsx")
    with pd.ExcelWriter(out) as writer:
        merged.to_excel(writer, sheet_name="All", index=False)
        for cohort, grp in merged.groupby("cohort"):
            grp.drop(columns=["cohort"]).to_excel(writer, sheet_name=str(cohort)[:31], index=False)

    print(f"\nMerged {len(merged)} rows -> {out}")
    print(merged.groupby("cohort")[["subject_id"]].count().rename(columns={"subject_id": "sessions"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
