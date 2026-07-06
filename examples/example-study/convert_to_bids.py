#!/usr/bin/env python3
"""Convert raw DICOM data from one or more study cohorts to BIDS and extract
MRI parameters.

Cohort definitions (source directories, session/timepoint mapping, subject-ID
prefixes) are read from the ``study`` section of a JSON config file — see
``config.example-study.json``. No paths are hardcoded; tool locations default
to ``PATH`` discovery.

Usage:
    python3 convert_to_bids.py [-c config.example-study.json]
"""

import os
import sys
import re
import json
import shutil
import subprocess
import logging
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np

# ─── Study configuration (populated by configure()) ──────────────────────────
RESULTS_DIR: Path = None
BIDS_DIR: Path = None
LOG_DIR: Path = None
DCM2NIIX = None
FSLMERGE = None
SKIP_PREFIXES: list = []
COHORTS: dict = {}

DEFAULT_CONFIG = Path(__file__).parent / "config.example-study.json"


def configure(config_path=None) -> dict:
    """Load study cohort definitions and tool paths from a JSON config.

    Populates the module globals RESULTS_DIR, BIDS_DIR, LOG_DIR, DCM2NIIX,
    FSLMERGE, SKIP_PREFIXES and COHORTS. Returns the raw config dict.
    """
    global RESULTS_DIR, BIDS_DIR, LOG_DIR, DCM2NIIX, FSLMERGE, SKIP_PREFIXES, COHORTS
    path = Path(config_path or os.environ.get("EXAMPLE_STUDY_CONFIG") or DEFAULT_CONFIG)
    with open(path) as f:
        raw = json.load(f)
    study = raw.get("study", {})
    RESULTS_DIR = Path(study["results_dir"])
    BIDS_DIR = Path(study.get("bids_root") or (RESULTS_DIR / "BIDS"))
    LOG_DIR = RESULTS_DIR / "logs"
    DCM2NIIX = study.get("dcm2niix") or shutil.which("dcm2niix")
    FSLMERGE = study.get("fslmerge") or shutil.which("fslmerge")
    SKIP_PREFIXES = list(study.get("skip_prefixes", []))
    COHORTS = {}
    for c in study.get("cohorts", []):
        COHORTS[c["name"]] = {
            "source": Path(c["source"]),
            "timepoints": c.get("timepoints"),
            "session": c.get("session"),
            "sub_prefix": c.get("sub_prefix", "sub-"),
        }
    return raw

# ─── PHI scrubbing of DICOM-derived JSON sidecars (the packaged `glym convert`
# relies on dcm2niix defaults and does not do this) ──────────────────────────
PHI_KEYS = frozenset({
    "PatientName",
    "PatientID",
    "PatientBirthDate",
    "PatientAge",
    "PatientSex",
    "PatientWeight",
    "AcquisitionDateTime",
    "AcquisitionTime",
    "StudyDate",
    "InstitutionName",
    "InstitutionAddress",
    "StationName",
    "DeviceSerialNumber",
    "InstitutionalDepartmentName",
    "ReferringPhysicianName",
    "PerformingPhysicianName",
    "OperatorsName",
})


def scrub_phi(json_path) -> None:
    """Remove PHI keys from a dcm2niix JSON sidecar in place."""
    p = Path(json_path)
    data = json.loads(p.read_text())
    changed = False
    for key in PHI_KEYS:
        if key in data:
            del data[key]
            changed = True
    if changed:
        p.write_text(json.dumps(data, indent=2))


# ─── Series classification ───────────────────────────────────────────────────
def classify_series(series_name: str):
    """
    Returns ('dwi_pa_b1500' | 'dwi_pa_b3000' | 'dwi_ap_b0' | 't1w' | None).
    Skips TRACEW and non-DTI/T1 series.
    """
    n = series_name.upper()
    # Skip derived/trace-weighted
    if "TRACEW" in n or "TRACE" in n or "ADC" in n:
        return None
    if n.startswith("DTI") or n.startswith("EP2D_DIFF"):
        if "B0" in n and "AP" in n:
            return "dwi_ap_b0"
        if "AP" in n and "B0" not in n:
            # AP DWI without explicit B0 tag – treat as b0 phase-encode
            return "dwi_ap_b0"
        if "B1500" in n or "1500" in n:
            return "dwi_pa_b1500"
        if "B3000" in n or "3000" in n:
            return "dwi_pa_b3000"
        # Generic DTI without b-value tag → skip (ambiguous)
        return None
    if n.startswith("T1_MPRAGE") or n.startswith("T1_MP_RAGE") or n.startswith("MPRAGE"):
        if "ISO" in n or "TRA" in n:
            return "t1w"
        return None
    return None


# ─── DICOM directory discovery ───────────────────────────────────────────────
def find_series_dirs(subject_dir: Path):
    """
    Given a subject directory, return a list of (series_dir, series_name) tuples
    containing actual DICOM (.IMA / .dcm) files.
    Handles both direct and 1-level-nested session wrappers.
    """
    results = []
    for item in subject_dir.iterdir():
        if not item.is_dir():
            continue
        # Check if this dir directly contains DICOM files
        dicom_files = list(item.glob("*.IMA")) + list(item.glob("*.dcm"))
        if dicom_files:
            results.append((item, item.name))
            continue
        # Otherwise descend one more level (session wrapper: accession folder or short ID)
        for sub_item in item.iterdir():
            if not sub_item.is_dir():
                continue
            dicom_files2 = list(sub_item.glob("*.IMA")) + list(sub_item.glob("*.dcm"))
            if dicom_files2:
                results.append((sub_item, sub_item.name))
    return results


# ─── Normalize subject ID ────────────────────────────────────────────────────
def normalize_subject_id(raw_id: str, prefix: str) -> str:
    """
    Strips year suffixes (_2, _3) from G cohort IDs and spaces from C cohort IDs.
    Returns BIDS-compatible sub-XXX string.
    """
    # Strip trailing _N year suffix (G013_2 → G013)
    clean = re.sub(r'_\d+$', '', raw_id)
    # Strip trailing annotations like ' noB1500'
    clean = clean.split()[0]
    # Ensure prefix is not doubled
    if clean.upper().startswith(prefix.replace("sub-", "").upper()):
        return f"sub-{clean}"
    return f"{prefix}{clean}"


# ─── dcm2niix conversion ─────────────────────────────────────────────────────
def run_dcm2niix(dicom_dir: Path, out_dir: Path, logger) -> list:
    """Runs dcm2niix and returns list of output NIfTI paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        DCM2NIIX, "-z", "y",
        "-o", str(out_dir),
        "-f", "%p_%s",
        "-b", "y",    # create JSON sidecar
        str(dicom_dir)
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        logger.warning(f"dcm2niix warning for {dicom_dir}: {result.stderr[:200]}")
    niftis = sorted(out_dir.glob("*.nii.gz"))
    # Scrub PHI from every JSON sidecar before it propagates into BIDS.
    for sidecar in out_dir.glob("*.json"):
        try:
            scrub_phi(sidecar)
        except Exception as e:
            logger.warning(f"PHI scrub failed for {sidecar}: {e}")
    return niftis


# ─── Parameter extraction ────────────────────────────────────────────────────
def extract_params_from_json(json_path: Path) -> dict:
    try:
        with open(json_path) as f:
            d = json.load(f)
    except Exception:
        return {}
    params = {}
    for key in ["RepetitionTime", "EchoTime", "FlipAngle", "SliceThickness",
                "PixelBandwidth", "MagneticFieldStrength", "Manufacturer",
                "ManufacturersModelName", "ProtocolName", "PhaseEncodingDirection",
                "TotalReadoutTime"]:
        if key in d:
            params[key] = d[key]
    if "AcquisitionMatrix" in d:
        params["AcquisitionMatrix"] = str(d["AcquisitionMatrix"])
    if "ImageOrientationPatientDICOM" not in d and "ImageOrientationPatient" in d:
        pass
    return params


def extract_dwi_params(bval_path: Path) -> dict:
    try:
        vals = [float(v) for v in bval_path.read_text().split() if v.strip()]
        unique_b = sorted(set(round(v / 100) * 100 for v in vals))
        return {
            "n_volumes": len(vals),
            "b_values": str(unique_b),
            "n_b0": sum(1 for v in vals if v < 50),
        }
    except Exception:
        return {}


# ─── BIDS file assembly ──────────────────────────────────────────────────────
def merge_dwi_pa(b1500_dir: Path, b3000_dir: Path, out_dir: Path, sub: str, ses: str, logger) -> dict:
    """
    Merges B1500 + B3000 into a single PA DWI NIfTI/bval/bvec/json.
    Returns dict of output files or empty dict on failure.
    """
    b1500_nii  = next(iter(sorted(b1500_dir.glob("*.nii.gz"))), None)
    b1500_bval = next(iter(sorted(b1500_dir.glob("*.bval"))), None)
    b1500_bvec = next(iter(sorted(b1500_dir.glob("*.bvec"))), None)
    b1500_json = next(iter(sorted(b1500_dir.glob("*.json"))), None)

    b3000_nii  = next(iter(sorted(b3000_dir.glob("*.nii.gz"))), None)
    b3000_bval = next(iter(sorted(b3000_dir.glob("*.bval"))), None)
    b3000_bvec = next(iter(sorted(b3000_dir.glob("*.bvec"))), None)

    if not all([b1500_nii, b1500_bval, b1500_bvec, b3000_nii, b3000_bval, b3000_bvec]):
        logger.warning(f"  Missing B1500/B3000 files for {sub}/{ses}; skipping PA merge")
        return {}

    base = f"{sub}_{ses}_acq-PA_dwi"
    out_nii  = out_dir / f"{base}.nii.gz"
    out_bval = out_dir / f"{base}.bval"
    out_bvec = out_dir / f"{base}.bvec"
    out_json = out_dir / f"{base}.json"

    # Merge NIfTIs
    cmd = [FSLMERGE, "-t", str(out_nii), str(b1500_nii), str(b3000_nii)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        logger.error(f"  fslmerge failed: {r.stderr[:200]}")
        return {}

    # Merge bvals (space-separated on single line)
    b1500_vals = b1500_bval.read_text().strip()
    b3000_vals = b3000_bval.read_text().strip()
    out_bval.write_text(b1500_vals + " " + b3000_vals + "\n")

    # Merge bvecs (3 rows, space-separated)
    def read_bvec(p):
        lines = [l.strip() for l in p.read_text().splitlines() if l.strip()]
        return lines

    bvec1 = read_bvec(b1500_bvec)
    bvec3 = read_bvec(b3000_bvec)
    if len(bvec1) == len(bvec3) == 3:
        merged = [f"{bvec1[i]} {bvec3[i]}" for i in range(3)]
        out_bvec.write_text("\n".join(merged) + "\n")
    else:
        logger.warning(f"  Unexpected bvec format for {sub}/{ses}")
        out_bvec.write_text("")

    if b1500_json:
        shutil.copy(b1500_json, out_json)

    return {"nii": out_nii, "bval": out_bval, "bvec": out_bvec, "json": out_json}


def copy_dwi_ap(ap_dir: Path, out_dir: Path, sub: str, ses: str, logger) -> dict:
    ap_nii  = next(iter(sorted(ap_dir.glob("*.nii.gz"))), None)
    ap_json = next(iter(sorted(ap_dir.glob("*.json"))), None)
    ap_bval = next(iter(sorted(ap_dir.glob("*.bval"))), None)
    ap_bvec = next(iter(sorted(ap_dir.glob("*.bvec"))), None)

    if not ap_nii:
        return {}

    base = f"{sub}_{ses}_acq-AP_dwi"
    out_nii  = out_dir / f"{base}.nii.gz"
    out_json = out_dir / f"{base}.json"
    out_bval = out_dir / f"{base}.bval"
    out_bvec = out_dir / f"{base}.bvec"

    shutil.copy(ap_nii, out_nii)
    if ap_json:
        shutil.copy(ap_json, out_json)

    # B0 only: trivial bval/bvec
    if ap_bval:
        shutil.copy(ap_bval, out_bval)
    else:
        n_vols = 1
        try:
            import nibabel as nib
            img = nib.load(str(ap_nii))
            n_vols = img.shape[3] if len(img.shape) > 3 else 1
        except Exception:
            pass
        out_bval.write_text(" ".join(["0"] * n_vols) + "\n")

    if ap_bvec:
        shutil.copy(ap_bvec, out_bvec)
    else:
        n_vols = 1
        out_bvec.write_text(
            "\n".join([" ".join(["0"] * n_vols)] * 3) + "\n"
        )

    return {"nii": out_nii, "json": out_json}


def copy_t1(t1_dir: Path, out_dir: Path, sub: str, ses: str, logger) -> dict:
    t1_nii  = next(iter(sorted(t1_dir.glob("*.nii.gz"))), None)
    t1_json = next(iter(sorted(t1_dir.glob("*.json"))), None)
    if not t1_nii:
        return {}

    base = f"{sub}_{ses}_T1w"
    out_nii  = out_dir / f"{base}.nii.gz"
    out_json = out_dir / f"{base}.json"

    shutil.copy(t1_nii, out_nii)
    if t1_json:
        shutil.copy(t1_json, out_json)

    return {"nii": out_nii, "json": out_json}


# ─── Main processing function ─────────────────────────────────────────────────
def process_subject_session(cohort_name, sub_id, ses_id, raw_subj_dir, bids_cohort_dir, logger):
    """
    Converts all relevant DICOM series for one subject-session.
    Returns a dict of extracted parameters.
    """
    logger.info(f"Processing {cohort_name}/{sub_id}/{ses_id}")

    # Discover series dirs
    series_list = find_series_dirs(raw_subj_dir)

    # Temp conversion dir
    tmp_dir = RESULTS_DIR / "tmp" / cohort_name / sub_id / ses_id
    tmp_dir.mkdir(parents=True, exist_ok=True)

    converted = {"dwi_pa_b1500": None, "dwi_pa_b3000": None, "dwi_ap_b0": None, "t1w": None}

    for series_dir, series_name in series_list:
        stype = classify_series(series_name)
        if stype is None:
            continue
        logger.info(f"  Converting {series_name} → {stype}")
        out_tmp = tmp_dir / stype
        niftis = run_dcm2niix(series_dir, out_tmp, logger)
        if niftis:
            converted[stype] = out_tmp
        else:
            logger.warning(f"  No NIfTI produced for {series_name}")

    # Build BIDS output dirs
    bids_sub_ses = bids_cohort_dir / sub_id / ses_id
    dwi_out = bids_sub_ses / "dwi"
    anat_out = bids_sub_ses / "anat"
    dwi_out.mkdir(parents=True, exist_ok=True)
    anat_out.mkdir(parents=True, exist_ok=True)

    # Assemble BIDS files
    row = {
        "cohort": cohort_name,
        "subject_id": sub_id,
        "session_id": ses_id,
        "has_T1": False,
        "has_DWI_PA": False,
        "has_DWI_AP": False,
    }

    # PA DWI (merged B1500+B3000)
    if converted["dwi_pa_b1500"] and converted["dwi_pa_b3000"]:
        files = merge_dwi_pa(
            converted["dwi_pa_b1500"], converted["dwi_pa_b3000"],
            dwi_out, sub_id, ses_id, logger
        )
        if files:
            row["has_DWI_PA"] = True
            if files.get("bval"):
                row.update(extract_dwi_params(files["bval"]))
            if files.get("json"):
                p = extract_params_from_json(files["json"])
                row["DWI_TR"] = p.get("RepetitionTime", "")
                row["DWI_TE"] = p.get("EchoTime", "")
                row["DWI_MagneticFieldStrength"] = p.get("MagneticFieldStrength", "")
                row["DWI_Manufacturer"] = p.get("Manufacturer", "")
                row["DWI_ProtocolName"] = p.get("ProtocolName", "")
    elif converted["dwi_pa_b1500"]:
        # Only B1500 (like C0013 noB1500 → copy as-is)
        b1500_nii  = next(iter(sorted(converted["dwi_pa_b1500"].glob("*.nii.gz"))), None)
        b1500_bval = next(iter(sorted(converted["dwi_pa_b1500"].glob("*.bval"))), None)
        b1500_bvec = next(iter(sorted(converted["dwi_pa_b1500"].glob("*.bvec"))), None)
        b1500_json = next(iter(sorted(converted["dwi_pa_b1500"].glob("*.json"))), None)
        base = f"{sub_id}_{ses_id}_acq-PA_dwi"
        if b1500_nii:
            shutil.copy(b1500_nii,  dwi_out / f"{base}.nii.gz")
            row["has_DWI_PA"] = True
        for ext, src in [(".bval", b1500_bval), (".bvec", b1500_bvec), (".json", b1500_json)]:
            if src:
                shutil.copy(src, dwi_out / f"{base}{ext}")
        if b1500_bval:
            row.update(extract_dwi_params(b1500_bval))
        if b1500_json:
            p = extract_params_from_json(b1500_json)
            row["DWI_TR"] = p.get("RepetitionTime", "")
            row["DWI_TE"] = p.get("EchoTime", "")
            row["DWI_MagneticFieldStrength"] = p.get("MagneticFieldStrength", "")
            row["DWI_Manufacturer"] = p.get("Manufacturer", "")
        logger.warning(f"  {sub_id}/{ses_id}: B3000 missing, using B1500 only")

    # AP DWI (B0)
    if converted["dwi_ap_b0"]:
        files = copy_dwi_ap(converted["dwi_ap_b0"], dwi_out, sub_id, ses_id, logger)
        if files:
            row["has_DWI_AP"] = True

    # T1w
    if converted["t1w"]:
        files = copy_t1(converted["t1w"], anat_out, sub_id, ses_id, logger)
        if files:
            row["has_T1"] = True
            if files.get("json"):
                p = extract_params_from_json(files["json"])
                row["T1_TR"] = p.get("RepetitionTime", "")
                row["T1_TE"] = p.get("EchoTime", "")
                row["T1_FlipAngle"] = p.get("FlipAngle", "")
                row["T1_ProtocolName"] = p.get("ProtocolName", "")

    return row


# ─── Enumerate subject-sessions per cohort ───────────────────────────────────
def enumerate_sessions(cohort_name, cfg):
    """
    Yields (sub_id, ses_id, raw_subj_dir) tuples for a cohort.
    """
    source = cfg["source"]
    prefix = cfg["sub_prefix"]

    if not source.is_dir():
        print(
            f"Source directory not found: {source} — did you edit "
            "config.example-study.json?",
            file=sys.stderr,
        )
        return

    if cfg.get("timepoints") is None:
        # EVT: single timepoint, subjects directly under source
        session = cfg["session"]
        for subj_dir in sorted(source.iterdir()):
            if not subj_dir.is_dir():
                continue
            sub_id = normalize_subject_id(subj_dir.name, prefix)
            yield sub_id, session, subj_dir
    else:
        for tp_name, ses_id in cfg["timepoints"].items():
            tp_dir = source / tp_name
            if not tp_dir.exists():
                continue
            for subj_dir in sorted(tp_dir.iterdir()):
                if not subj_dir.is_dir():
                    continue
                # Skip session-wrapper folders configured via skip_prefixes
                if any(subj_dir.name.startswith(p) for p in SKIP_PREFIXES):
                    continue
                sub_id = normalize_subject_id(subj_dir.name, prefix)
                yield sub_id, ses_id, subj_dir


# ─── Main ────────────────────────────────────────────────────────────────────
def main():
    import argparse
    ap = argparse.ArgumentParser(description="Convert study DICOM cohorts to BIDS")
    ap.add_argument("-c", "--config", default=None,
                    help="Study config JSON (default: config.example-study.json)")
    args = ap.parse_args()
    configure(args.config)

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = LOG_DIR / f"convert_{ts}.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout),
        ],
    )
    logger = logging.getLogger()

    logger.info("=== BIDS conversion pipeline started ===")

    rows = []

    for cohort_name, cfg in COHORTS.items():
        bids_cohort_dir = BIDS_DIR / cohort_name
        logger.info(f"\n{'='*60}")
        logger.info(f"Cohort: {cohort_name}")
        logger.info(f"{'='*60}")

        for sub_id, ses_id, raw_subj_dir in enumerate_sessions(cohort_name, cfg):
            # Skip if already done
            bids_sub_ses = bids_cohort_dir / sub_id / ses_id
            if bids_sub_ses.exists() and any(bids_sub_ses.rglob("*.nii.gz")):
                logger.info(f"  Skipping {sub_id}/{ses_id} (already converted)")
                # Still read params from existing JSON
                row = {"cohort": cohort_name, "subject_id": sub_id, "session_id": ses_id,
                       "has_T1": any(bids_sub_ses.rglob("*T1w.nii.gz")),
                       "has_DWI_PA": any(bids_sub_ses.rglob("*PA*dwi.nii.gz")),
                       "has_DWI_AP": any(bids_sub_ses.rglob("*AP*dwi.nii.gz"))}
                # Read params from JSON sidecars
                for j in sorted(bids_sub_ses.rglob("*PA*dwi.json")):
                    p = extract_params_from_json(j)
                    row.update({"DWI_TR": p.get("RepetitionTime",""), "DWI_TE": p.get("EchoTime",""),
                                "DWI_MagneticFieldStrength": p.get("MagneticFieldStrength",""),
                                "DWI_Manufacturer": p.get("Manufacturer","")})
                    bval = j.with_suffix("").with_suffix(".bval")
                    if bval.exists():
                        row.update(extract_dwi_params(bval))
                    break
                for j in sorted(bids_sub_ses.rglob("*T1w.json")):
                    p = extract_params_from_json(j)
                    row.update({"T1_TR": p.get("RepetitionTime",""), "T1_TE": p.get("EchoTime",""),
                                "T1_FlipAngle": p.get("FlipAngle",""), "T1_ProtocolName": p.get("ProtocolName","")})
                    break
                rows.append(row)
                continue

            try:
                row = process_subject_session(
                    cohort_name, sub_id, ses_id, raw_subj_dir, bids_cohort_dir, logger
                )
                rows.append(row)
            except Exception as e:
                logger.error(f"  ERROR processing {sub_id}/{ses_id}: {e}", exc_info=True)
                rows.append({"cohort": cohort_name, "subject_id": sub_id,
                             "session_id": ses_id, "error": str(e)})

    # ─── Write Excel summary ─────────────────────────────────────────────────
    df = pd.DataFrame(rows)
    col_order = [
        "cohort", "subject_id", "session_id",
        "has_T1", "has_DWI_PA", "has_DWI_AP",
        "n_volumes", "b_values", "n_b0",
        "DWI_TR", "DWI_TE", "DWI_MagneticFieldStrength", "DWI_Manufacturer", "DWI_ProtocolName",
        "T1_TR", "T1_TE", "T1_FlipAngle", "T1_ProtocolName",
        "error",
    ]
    # Only include columns that exist
    col_order = [c for c in col_order if c in df.columns]
    extra = [c for c in df.columns if c not in col_order]
    df = df[col_order + extra]

    xlsx_path = RESULTS_DIR / "parameters_summary.xlsx"
    df.to_excel(xlsx_path, index=False)
    logger.info(f"\nSummary written to: {xlsx_path}")
    logger.info(f"Total sessions processed: {len(rows)}")
    logger.info("=== Done ===")

    # Clean up tmp dirs
    tmp_root = RESULTS_DIR / "tmp"
    if tmp_root.exists():
        shutil.rmtree(tmp_root)


if __name__ == "__main__":
    main()
