# Third-Party Software, Atlases & Templates

`glymphatic-mri-pipeline` (the `glym` orchestration code) is MIT-licensed. It
**wraps** and, at `glym setup` time, **downloads** third-party software,
atlases, and templates that retain their own licenses and citation
requirements. Nothing in this list is redistributed inside this repository; the
list documents what `glym setup` fetches and how to cite it.

## Wrapped neuroimaging tools (user-installed via `glym doctor` / `glym setup`)

| Tool | License | Notes |
|---|---|---|
| FSL | FSL license (free for non-commercial/academic use; not OSI) | flirt/eddy/topup/bet/fslmaths/dtifit |
| FreeSurfer | FreeSurfer Software License (requires per-user `license.txt`) | recon-all |
| ANTs | Apache-2.0 | N4BiasFieldCorrection, registration, tensor resampling (ALPS) |
| MRtrix3 | MPL-2.0 | mrconvert and diffusion tooling |
| QIT (Quantitative Imaging Toolkit) | See QIT distribution terms | optional (TTI / Frangi) |
| dcm2niix | BSD-2-Clause / public-domain components | DICOM → NIfTI |
| DIPY | BSD-3-Clause | Free-water elimination, median_otsu masking |
| PreQual | See MASILab/PreQual terms | used via iDIO |

## iDIO pipeline (bash steps 1–5; download-at-setup)

- **Source:** upstream iDIO diffusion pipeline. iDIO integrates MRtrix3, FSL,
  ANTs, and PreQual; its `README` provides a citation list.
- **License status:** Upstream repo confirmed at `github.com/iDIO4dMRI/iDIO`
  (GitHub organization `iDIO4dMRI`; pipeline described in Chen et al.,
  *Human Brain Mapping* 44(7):2669–2683, 2023, doi:10.1002/hbm.26239). Checked
  2026-07-06: the GitHub API repository record reports `license: null`, and the
  repo's root file listing (`0_CheckData.sh`, `1_DWIprep.sh` … `7_NetworkProc.sh`,
  `Main.sh`, `SetUpiDIOArg.sh`, `README.md`, `python/`, `share/`) contains no
  `LICENSE`/`LICENSE.md`/`COPYING` file — no explicit open-source license found
  upstream. Until an explicit redistributable license is confirmed upstream,
  iDIO is **fetched at setup from its official source and NOT committed** to
  this repository.
- **Obtaining it:** `glym setup` installs iDIO into `~/.cache/glym/vendor/iDIO`.
  Export `GLYM_IDIO_URL=<url to an iDIO release .tar.gz>` before running
  `glym setup`, or place an extracted iDIO tree at that path (or set `iDIO_HOME`
  / `tool_paths.idio_home` in your config) yourself. `glym doctor` reports
  whether iDIO was found.
- **Citation:** cite iDIO per its upstream `README` "Please cite" section
  (including Chen et al., *Human Brain Mapping* 2023), plus the underlying
  FSL / MRtrix3 / ANTs / PreQual references.

## Atlases & templates (per-file license + citation)

These are the reference atlases/templates the pipeline can use. The download
manifest (`glym/data/atlases/manifest.json`) is not yet populated, so for now
supply any atlas you need manually — e.g. the arterial atlas for the regional
stage via `analyze_dwi.regional.atlas_file`. The exception is the JHU-ICBM atlas:
the ALPS stage reads it from your own FSL installation
(`$FSLDIR/data/atlases/JHU`) and builds its ROI masks from it at run time.
Each retains its own license:

| Atlas / template | License | Citation |
|---|---|---|
| MNI152 ICBM 2009c nonlinear asymmetric | ICBM / free for research | Fonov et al., NeuroImage 2011; Fonov et al., NeuroImage 2009 (Suppl.) |
| JHU-ICBM (FSL-bundled DTI atlas) | FSL / JHU terms | Mori et al., 2008; Hua et al., NeuroImage 2008 |
| MICCAI2012 / OASIS multi-atlas labels | OASIS / MICCAI2012 challenge terms | Landman & Warfield, MICCAI 2012 Workshop; OASIS (Marcus et al., 2007) |
| AAL3 | **Academic use only** | Rolls et al., NeuroImage 2020 |
| HCPex | See HCPex terms | Huang et al., Brain Struct Funct 2022 |
| HCPMMP (Glasser 360) | See HCP terms | Glasser et al., Nature 2016 |
| Schaefer2018 (400-parcel; Yeo-network) | MIT (CBIG) | Schaefer et al., Cerebral Cortex 2018 |
| Yeo 7/17-network | Free for research (CBIG) | Yeo et al., J Neurophysiol 2011 |

## Arterial territory atlas (regional analysis)

- **ArterialAtlas (ACA/MCA/PCA + whole-brain, MNI152 space)** — used by the
  generalized regional stage. Cite the ArterialAtlas source and confirm its
  redistribution/download terms before adding it to the manifest
  (`glym/data/atlases/manifest.json`); supply it via
  `analyze_dwi.regional.atlas_file` for now.
