#!/usr/bin/env python3
"""Generate parameters_summary.xlsx from already-converted BIDS data.

Extracts scan parameters from existing JSON/bval sidecars. Can run any time.

Usage:
    python3 generate_excel.py --bids-dir /path/to/BIDS [--out parameters_summary.xlsx]
"""

import argparse
import json
from pathlib import Path
import pandas as pd


def extract_params_from_json(json_path: Path) -> dict:
    try:
        with open(json_path) as f:
            d = json.load(f)
    except Exception:
        return {}
    keys = ["RepetitionTime", "EchoTime", "FlipAngle", "SliceThickness",
            "MagneticFieldStrength", "Manufacturer", "ManufacturersModelName",
            "ProtocolName", "PhaseEncodingDirection"]
    return {k: d[k] for k in keys if k in d}


def extract_dwi_params(bval_path: Path) -> dict:
    try:
        vals = [float(v) for v in bval_path.read_text().split() if v.strip()]
        unique_b = sorted(set(round(v / 100) * 100 for v in vals))
        return {
            "n_volumes": len(vals),
            "b_values": str(unique_b),
            "n_b0": sum(1 for v in vals if v < 50),
            "n_directions": sum(1 for v in vals if v > 50),
        }
    except Exception:
        return {}


def main() -> int:
    ap = argparse.ArgumentParser(description="Summarize BIDS scan parameters to Excel")
    ap.add_argument("--bids-dir", required=True, type=Path,
                    help="BIDS root: <bids-dir>/<cohort>/<sub>/<ses>/{dwi,anat}")
    ap.add_argument("--out", default=None, type=Path,
                    help="Output xlsx (default: <bids-dir parent>/parameters_summary.xlsx)")
    args = ap.parse_args()

    rows = []
    for cohort_dir in sorted(p for p in args.bids_dir.iterdir() if p.is_dir()):
        cohort = cohort_dir.name
        for sub_dir in sorted(p for p in cohort_dir.iterdir() if p.is_dir()):
            for ses_dir in sorted(p for p in sub_dir.iterdir() if p.is_dir()):
                row = {"cohort": cohort, "subject_id": sub_dir.name, "session_id": ses_dir.name,
                       "has_T1": False, "has_DWI_PA": False, "has_DWI_AP": False}
                dwi_dir = ses_dir / "dwi"
                anat_dir = ses_dir / "anat"

                pa_nii = next(iter(sorted(dwi_dir.glob("*PA*dwi.nii.gz"))), None) if dwi_dir.exists() else None
                if pa_nii:
                    row["has_DWI_PA"] = True
                    bval = pa_nii.with_suffix("").with_suffix(".bval")
                    if bval.exists():
                        row.update(extract_dwi_params(bval))
                    json_f = pa_nii.with_suffix("").with_suffix(".json")
                    if json_f.exists():
                        p = extract_params_from_json(json_f)
                        row.update({
                            "DWI_TR": p.get("RepetitionTime", ""),
                            "DWI_TE": p.get("EchoTime", ""),
                            "DWI_MagneticFieldStrength": p.get("MagneticFieldStrength", ""),
                            "DWI_Manufacturer": p.get("Manufacturer", ""),
                            "DWI_ProtocolName": p.get("ProtocolName", ""),
                            "DWI_PhaseEncoding": p.get("PhaseEncodingDirection", ""),
                        })

                ap_nii = next(iter(sorted(dwi_dir.glob("*AP*dwi.nii.gz"))), None) if dwi_dir.exists() else None
                if ap_nii:
                    row["has_DWI_AP"] = True

                t1_nii = next(iter(sorted(anat_dir.glob("*T1w.nii.gz"))), None) if anat_dir.exists() else None
                if t1_nii:
                    row["has_T1"] = True
                    json_f = t1_nii.with_suffix("").with_suffix(".json")
                    if json_f.exists():
                        p = extract_params_from_json(json_f)
                        row.update({
                            "T1_TR": p.get("RepetitionTime", ""),
                            "T1_TE": p.get("EchoTime", ""),
                            "T1_FlipAngle": p.get("FlipAngle", ""),
                            "T1_ProtocolName": p.get("ProtocolName", ""),
                            "T1_Manufacturer": p.get("Manufacturer", ""),
                            "T1_MagneticFieldStrength": p.get("MagneticFieldStrength", ""),
                            "T1_SliceThickness": p.get("SliceThickness", ""),
                        })

                rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        print("No converted data found yet.")
        return 0

    col_order = [
        "cohort", "subject_id", "session_id",
        "has_T1", "has_DWI_PA", "has_DWI_AP",
        "n_volumes", "n_b0", "n_directions", "b_values",
        "DWI_TR", "DWI_TE", "DWI_MagneticFieldStrength", "DWI_Manufacturer", "DWI_ProtocolName", "DWI_PhaseEncoding",
        "T1_TR", "T1_TE", "T1_FlipAngle", "T1_ProtocolName", "T1_Manufacturer", "T1_MagneticFieldStrength", "T1_SliceThickness",
    ]
    col_order = [c for c in col_order if c in df.columns]
    extra = [c for c in df.columns if c not in col_order]
    df = df[col_order + extra]

    out = args.out or (args.bids_dir.parent / "parameters_summary.xlsx")
    df.to_excel(out, index=False)
    print(f"Written {len(df)} rows to {out}")
    print("\nBreakdown by cohort:")
    print(df.groupby("cohort")[["has_T1", "has_DWI_PA", "has_DWI_AP"]].sum().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
