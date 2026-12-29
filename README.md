# glymphatic-mri-pipeline

A unified, one-command neuroimaging pipeline that turns T1w + diffusion MRI into
glymphatic analysis outputs (PVS, FWE, TTI, ALPS). It **auto-detects which
external tools you are missing and tells you how to install them**, then runs
DICOM → BIDS → preprocessing → analysis from a single config file.

![CI](https://github.com/ChaoHsinDing/glymphatic-mri-pipeline/actions/workflows/ci.yml/badge.svg)

```
DICOM → BIDS → Preprocessing → Analysis
                    │
        ┌───────────┴───────────┐
    DWI Track                T1 Track
   (iDIO 1–5)          (iDIO 4 + FreeSurfer)
        │                       │
   ┌────┴────┐              ┌───┴───┐
   │ FWE TTI │              │  PVS  │
   │  ALPS   │              └───────┘
   └─────────┘
```

| Analysis | Description | Key output |
|----------|-------------|------------|
| **PVS** | Perivascular Space mapping (from T1w) | `PVS_Mapping.nii.gz` |
| **FWE** | Free Water Elimination (from DWI) | `FW_F.nii.gz`, `FW_FA.nii.gz`, `FW_MD.nii.gz` |
| **TTI** | Tissue Tensor Imaging (from DWI) | `Result.bti` |
| **ALPS** | Along Perivascular Spaces index | `ALPS_index.csv` |
| **Regional** *(optional)* | Per-territory (ACA/MCA/PCA) stats | per-territory means/volumes |

## Quick start

```bash
git clone https://github.com/ChaoHsinDing/glymphatic-mri-pipeline.git
cd glymphatic-mri-pipeline

pip install -e ".[dev]"      # install the glym package (or: source setup.sh)

glym setup                    # fetch iDIO (needs GLYM_IDIO_URL — see below); discover tool paths
glym doctor                   # report which required tools are present + how to install the rest
glym init -o myconfig.json    # generate a ready-to-run config (auto-fills discovered paths)
glym run -c myconfig.json     # run the full pipeline (preflight-gated)
```

> **Before `glym setup`:** iDIO carries no redistributable license, so it is not
> bundled. Point setup at an iDIO release archive with
> `export GLYM_IDIO_URL=<url to an iDIO .tar.gz>` (or place an extracted iDIO
> tree at `~/.cache/glym/vendor/iDIO`, or set `iDIO_HOME` /
> `tool_paths.idio_home`). See [THIRD_PARTY.md](THIRD_PARTY.md). Reference
> atlases for the optional regional stage are not auto-downloaded yet — supply
> them manually via `analyze_dwi.regional.atlas_file`.

`glym run` refuses to start if a **required** tool is missing, so multi-hour
runs never fail late on a missing binary. Pass `--skip-preflight` to bypass.

### `glym doctor` — auto-detect what's missing

`glym doctor` checks every dependency, marks each **required / optional /
examples-only**, and for anything missing prints an official download URL plus a
copy-pasteable install command. `glym install-deps` auto-installs the
conda/pip-installable ones for you.

## Commands

| Command | Description |
|---------|-------------|
| `glym doctor [--json]` | Detect dependencies + print install guidance (supersedes `glym check`) |
| `glym setup` | Fetch iDIO (via `GLYM_IDIO_URL`) and discover tool paths |
| `glym init -o config.json` | Generate a config, auto-filling discovered tool paths |
| `glym install-deps` | Auto-install the auto-installable dependencies (conda/pip) |
| `glym validate -c config.json` | Show the subject compatibility matrix |
| `glym convert -c config.json` | DICOM → BIDS |
| `glym preprocess -c config.json` | iDIO steps 1–5 + FreeSurfer recon-all |
| `glym analyze-t1 -c config.json` | PVS mapping |
| `glym analyze-dwi -c config.json [--modules fwe,tti,alps]` | FWE / TTI / ALPS |
| `glym run -c config.json [--skip-preflight] [--skip-convert]` | Full pipeline |

## Configuration

Only `bids_dir` is required; everything else has a sensible default. Start from
`config.example.json`.

| Option | Description | Default |
|--------|-------------|---------|
| `bids_dir` | Path to the BIDS dataset | **required** |
| `dicom_dir` | Path to DICOMs (for conversion) | optional |
| `cores_total` | Total CPU cores to use | 4 |
| `max_parallel_subjects` | Max subjects processed in parallel | 4 |
| `preprocess.cuda` | GPU eddy | false |
| `analyze_t1.pvs.enabled` / `.threshold` | PVS mapping / threshold (null = auto IQR) | true / null |
| `analyze_dwi.fwe.enabled` / `.mask_fallback` | Free-water elimination / `median_otsu` fallback | true / `median_otsu` |
| `analyze_dwi.tti.enabled` / `.shells` | Tissue tensor imaging / b-shells | false / `[0,1500,3000]` |
| `analyze_dwi.alps.enabled` | ALPS index (needs a shell between b=700 and 1600) | true |
| `analyze_dwi.regional.enabled` | Per-territory (ACA/MCA/PCA) analysis | false |
| `convert.merge_shells` | Merge separate shell acquisitions on convert | false |

## Input data (BIDS)

```
bids_dataset/
├── sub-001/
│   ├── anat/sub-001_T1w.nii.gz(+.json)
│   └── dwi/ sub-001_dwi.nii.gz(+.bval/.bvec/.json)
└── dataset_description.json
```

Recommended: T1w 3D MPRAGE ~1 mm; DWI multi-shell (b=0/1500/3000) with AP/PA;
≥6 directions for DTI. ALPS needs a shell between b=700 and 1600, and warns
outside 800–1200. Outputs land under `bids_dir/derivatives/glym/`.

## Dependencies

The `glym` orchestration code is MIT-licensed. It **wraps** external tools that
keep their own licenses, and **fetches iDIO** at `glym setup` time (it is not
redistributed here — set `GLYM_IDIO_URL`). Reference atlases for the optional
regional stage are not auto-downloaded yet; supply them manually. Run
`glym doctor` for live status + install guidance.

| Tool | Class | Purpose |
|------|-------|---------|
| FSL 6.0+, MRtrix3 3.0+, ANTs 2.0+ (2.6.2+ for ALPS), FreeSurfer 7.0+, dcm2niix | required | preprocessing + conversion; ALPS (ANTs, and the JHU atlas inside FSL) |
| iDIO (fetched by `glym setup`) | required | DWI/T1 preprocessing (steps 1–5) |
| numpy / scipy / pandas / nibabel / dipy / click | required | installed with `glym` |
| QIT | optional | TTI + Frangi PVS |
| CUDA | optional | GPU eddy |
| MATLAB + Diffusion Toolbox | examples only | full-fidelity MATLAB PVS (see `examples/`) |

See [THIRD_PARTY.md](THIRD_PARTY.md) for per-tool and per-atlas licenses and
citations, and [docs/METHODS.md](docs/METHODS.md) for publication-ready methods.

## Repository layout

```
glymphatic-mri-pipeline/
├── glym/                # the Python package (cli, doctor, setup_deps, convert,
│                        #   preprocess, validate, analyze_t1, analyze_dwi,
│                        #   regional, report, alps/, pvs/, utils/, data/atlases/)
├── tests/               # core test suite (external tools mocked)
├── examples/example-study/   # de-identified, config-driven reproduction template
├── config.example.json  ·  pyproject.toml  ·  setup.sh
├── LICENSE (MIT)  ·  THIRD_PARTY.md  ·  CITATION.cff
└── docs/METHODS.md
```

iDIO (bash preprocessing) is fetched by `glym setup` (set `GLYM_IDIO_URL`);
reference atlases for the optional regional stage are supplied manually.

## Examples

`examples/example-study/` is a de-identified, config-driven template of a full
multi-cohort study: DICOM→BIDS conversion (with DICOM-JSON PHI scrubbing),
batch orchestration, per-territory analysis, and the optional MATLAB PVSMapping
path. Copy it and point its `config.example-study.json` at your data.

## Troubleshooting

- **A required tool shows `[✗]`** — run `glym doctor` and follow the printed
  install command/URL; `glym install-deps` handles the conda/pip-installable ones.
- **`FREESURFER_HOME` / `QIT` not found** — install them, then re-run
  `glym setup` (or export `FREESURFER_HOME` / `QIT_HOME` and `source setup.sh`).
- **recon-all is slow** — FreeSurfer takes hours per subject; raise
  `max_parallel_subjects` to run subjects concurrently.
- **Out of memory during FWE** — lower `max_parallel_subjects`.

## Citation

See [CITATION.cff](CITATION.cff). Please also cite the underlying tools: FSL
(Jenkinson 2012), MRtrix3 (Tournier 2019), ANTs (Avants 2011), FreeSurfer
(Fischl 2012), DIPY (Garyfallidis 2014), QIT (Cabeen 2018), and iDIO (Chen 2023).

ALPS implementation based on in-house code by HeatherHsu (v1.0, 2021).

## License

MIT — see [LICENSE](LICENSE). Wrapped tools and bundled-at-setup atlases retain
their own licenses; see [THIRD_PARTY.md](THIRD_PARTY.md).
