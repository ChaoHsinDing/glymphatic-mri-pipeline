# Example Study — reproducibility layer

This directory is a **de-identified template** showing how the `glym`
pipeline was driven across a multi-cohort, multi-session MRI study. It
contains no patient data and no institution identifiers — every path is a
`/path/to/...` placeholder you replace with your own.

Use it as a worked example: copy the scripts and
`config.example-study.json`, edit the cohort definitions, and run.

## What's here

| File | Purpose |
|---|---|
| `config.example-study.json` | Template config: glym analysis fields + a `study` section defining cohorts, source dirs, and tool paths. |
| `convert_to_bids.py` | Multi-cohort DICOM to BIDS converter. Merges multi-shell PA DWI, handles AP b0 + T1w, and **scrubs PHI** from every JSON sidecar. |
| `parallel_convert.py` | Thread-pool wrapper over `convert_to_bids.py`. |
| `generate_excel.py` | Rebuild the scan-parameter summary from already-converted BIDS. |
| `run_pipeline.sh` | End-to-end driver: `glym preprocess` then `analyze_study.py` then merge. |
| `run_remaining.sh` | Resume driver with a live progress monitor. |
| `analyze_study.py` | Session-aware analysis: FWE / ALPS / PVS + arterial-territory (ACA/MCA/PCA) regional stats + optional lesion-mask exclusion. |
| `run_pvsmapping.sh` | **Required (analysis)** full MATLAB Frangi PVS mapping — called unconditionally by `analyze_study.py`'s analysis stage; there is no native-Python fallback in this example. |
| `merge_analyses.py` | Merge per-cohort `analyses_summary.xlsx` into one workbook. |
| `tests/test_convert_to_bids.py` | Unit test for the PHI scrubber. |

## Prerequisites

1. Install and set up the core pipeline (from the repo root):
   ```bash
   pip install -e .
   glym setup      # fetch iDIO (set GLYM_IDIO_URL), discover tool paths
   glym doctor     # confirm required tools are present
   ```
2. `dcm2niix` and `fslmerge` (FSL) on `PATH` for the conversion step.
3. **MATLAB PVS mapping — hard-required to run the analysis stage.**
   `run_pipeline.sh`'s analysis step calls `analyze_study.py`, whose
   `analyze_session()` invokes `run_pvs_via_pvsmapping_sh(...)`
   unconditionally as step 3 of every session. There is **no fallback** to
   the native-Python PVS in this example — without the following, the
   analysis stage will fail:

   - **MATLAB** (R2019b+), with the **Image Processing Toolbox**.
   - The **Diffusion Toolbox / PVSMapping** library (Frangi + arterial-atlas
     masking + the `Frangi_threshold.m` / `Frangi_IQR.m` helpers and the
     `Atlas_MNI152` arterial atlas), with `PVSMAPPING_LIB` pointed at its
     `lib` directory.

   Neither can be auto-installed. Obtain MATLAB from MathWorks
   (https://www.mathworks.com/) under your institution's license, and the
   Diffusion Toolbox from its distributor. Then point the wrapper at the lib
   directory:

   ```bash
   export PVSMAPPING_LIB=/path/to/DiffusionToolbox/PVSMapping/lib
   export FREESURFER_HOME=/path/to/freesurfer
   bash run_pvsmapping.sh -recon /path/to/fs/recon -o /path/to/out -thr 2.3
   ```

   If QIT's MATLAB NIfTI toolbox is not auto-discovered, set `QIT_NIFTI_TB`
   to it explicitly.

## Configure

Edit `config.example-study.json`. The `study` section drives conversion:

```json
"study": {
  "results_dir": "/path/to/study",
  "bids_root":   "/path/to/study/BIDS",
  "skip_prefixes": [],
  "dcm2niix": null,
  "fslmerge": null,
  "cohorts": [
    {"name": "example-study", "source": "/path/to/raw_dicom/example-study",
     "sub_prefix": "sub-", "session": "ses-01", "timepoints": null},
    {"name": "cohort-longitudinal", "source": "/path/to/raw_dicom/cohort-longitudinal",
     "sub_prefix": "sub-L",
     "timepoints": {"baseline": "ses-baseline", "followup-year1": "ses-yr1"}}
  ]
}
```

- `timepoints: null` — single-session cohort (subjects directly under `source`).
- `timepoints: {dir: ses-label}` — longitudinal cohort.
- `skip_prefixes` — folder-name prefixes to skip (e.g. accession wrappers).
- `dcm2niix` / `fslmerge` — `null` means discover on `PATH`.

The glym analysis fields (`bids_dir`, `stroke_mask_dir`, `preprocess`,
`analyze_t1`, `analyze_dwi`, ...) are read by `analyze_study.py` and the core
`glym` CLI.

## Run

```bash
# 1. DICOM to BIDS (all cohorts)
python3 parallel_convert.py -c config.example-study.json --workers 4

# 2. Scan-parameter summary (optional)
python3 generate_excel.py --bids-dir /path/to/study/BIDS

# 3. Preprocess + analyze + merge
bash run_pipeline.sh --config config.example-study.json --cohorts "example-study"
```

To run one config per cohort, create `config.<cohort>.json` next to this
README; the drivers pick it up automatically and fall back to
`config.example-study.json` otherwise.

## Privacy

All DICOM JSON sidecars are PHI-scrubbed on conversion (`scrub_phi` removes
`PatientName`, `PatientID`, `PatientBirthDate`, `InstitutionName`,
`InstitutionAddress`, `StationName`, `DeviceSerialNumber`, and related
fields — see `PHI_KEYS` in `convert_to_bids.py` for the full list). This
template ships with zero patient data.
