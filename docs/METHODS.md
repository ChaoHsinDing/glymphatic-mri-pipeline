# Methods

## Overview

Neuroimaging data were processed using a comprehensive pipeline integrating established preprocessing tools with specialized glymphatic analysis modules. Raw DICOM data were converted to Brain Imaging Data Structure (BIDS) format, followed by diffusion-weighted image (DWI) preprocessing including denoising, Gibbs ringing removal, susceptibility and eddy current correction, and bias field correction. T1-weighted images underwent bias correction, brain extraction, and tissue segmentation. Cortical reconstruction was performed using FreeSurfer. Four glymphatic-related metrics were derived: perivascular space (PVS) mapping from T1-weighted images using Frangi tubular filtering, and from DWI data: free water elimination (FWE), tissue tensor imaging (TTI), and the diffusion along perivascular spaces (ALPS) index.

## 1. MRI Data Preprocessing

### 1.1 DICOM to BIDS Conversion

Raw DICOM images were converted to NIfTI format and organized according to the Brain Imaging Data Structure (BIDS) specification using dcm2niix (Li et al., 2016). T1-weighted and diffusion-weighted sequences were automatically identified and placed in appropriate BIDS directories (`anat/` and `dwi/` respectively).

### 1.2 Diffusion-Weighted Image Preprocessing

DWI preprocessing was performed using a multi-step pipeline adapted from the iDIO framework:

1. **Gibbs Ringing Removal**: Gibbs ringing artifacts were removed using MRtrix3's `mrdegibbs` command, which implements the method of Kellner et al. (2016).

2. **Denoising**: Thermal noise was reduced using MRtrix3's `dwidenoise` command (Veraart et al., 2016), which applies Marchenko-Pastur PCA-based denoising. This step was skipped if the reconstruction matrix was interpolated from a smaller acquisition matrix.

3. **Susceptibility Distortion Correction**: When opposite phase-encoding direction acquisitions were available (e.g., AP/PA), susceptibility-induced distortions were corrected using FSL's `topup` tool (Andersson et al., 2003) with the `b02b0.cnf` configuration. Total readout time was extracted from BIDS JSON sidecar files.

4. **Eddy Current and Motion Correction**: Eddy current distortions and subject motion were corrected using FSL's `eddy` (Andersson & Sotiropoulos, 2016). GPU acceleration (`eddy_cuda`) was used when available. For multiband acquisitions with slice timing information, slice-to-volume motion correction was enabled (`--mporder=8`, `--s2v_lambda=1`, `--s2v_niter=5`). Outlier replacement (`--ol_type`) was enabled when slice timing information was present. Quality control metrics were generated using `eddy_quad`.

5. **Bias Field Correction**: B1 field inhomogeneity was corrected using MRtrix3's `dwibiascorrect` with ANTs N4 (Tustison et al., 2010).

6. **Brain Mask Generation**: A brain mask was created from the mean b=0 image using FSL's `bet` with fractional intensity threshold of 0.2 and robust brain center estimation (`-f 0.2 -R`).

**Configurable parameters:**
- B-zero threshold: `10` s/mm² (configurable via `preprocess.bzero_threshold`)
- CUDA acceleration: disabled by default; opt-in (configurable via `preprocess.cuda`). When enabled, `eddy_cuda` is used if a compatible GPU/CUDA toolkit is present.
- Slice-to-volume correction: disabled by default (configurable via `preprocess.slice_to_volume`)

### 1.3 T1-Weighted Image Preprocessing

T1w images were preprocessed using the following steps:

1. **Gibbs Ringing Removal**: Applied using MRtrix3's `mrdegibbs`.

2. **Bias Field Correction**: B1 inhomogeneity correction was performed using ANTs N4BiasFieldCorrection (Tustison et al., 2010) with the following parameters: shrink factor = 4, spline distance = 180mm, convergence = 50×50×50 iterations with threshold 0.0.

3. **Brain Extraction**: Brain extraction was performed using ANTs `antsBrainExtraction.sh` with the MICCAI 2012 multi-atlas template (T_template0.nii.gz) and associated probability masks.

4. **Tissue Segmentation**: Five-tissue-type (5TT) segmentation was generated using MRtrix3's `5ttgen fsl` with `-sgm_amyg_hipp` option for improved subcortical gray matter delineation. This segmentation distinguishes cortical gray matter, subcortical gray matter, white matter, cerebrospinal fluid, and pathological tissue.

### 1.4 DWI-T1 Registration

T1w images were registered to diffusion space using a two-stage approach:

1. **Initial Alignment**: 6-DOF rigid registration using FSL's `flirt` with correlation ratio cost function.

2. **Boundary-Based Registration**: Refined registration using FSL's boundary-based registration (BBR) with white matter segmentation (`-cost bbr -wmseg`) as described by Greve & Fischl (2009).

Transformation matrices were converted to MRtrix format using `transformconvert` for consistent application across analysis modules.

## 2. Anatomical Analysis

### 2.1 FreeSurfer Cortical Reconstruction

Cortical surface reconstruction and subcortical segmentation were performed using FreeSurfer's `recon-all` pipeline (version 7.0+; Fischl, 2012). This included:

- Intensity normalization and skull stripping
- Subcortical volumetric segmentation (aseg)
- White matter segmentation and tessellation
- Surface inflation and registration to spherical atlas
- Cortical parcellation using the Desikan-Killiany atlas (Desikan et al., 2006)
- Generation of brain.mgz (skull-stripped brain volume)

FreeSurfer's automatic segmentation (aseg.mgz) provided labels for downstream regional analyses including cerebellum and ventricle identification.

## 3. Diffusion Tensor Analysis

### 3.1 DTI Model Fitting

Diffusion tensor imaging (DTI) analysis was restricted to shells with b-values < 1500 s/mm² to minimize non-Gaussian diffusion effects. The minimum requirement was at least 6 unique diffusion directions.

Tensor fitting was performed using FSL's `dtifit` with weighted least squares estimation (`-w` flag) and sum of squared errors output (`--sse`). Input data consisted of the mean b=0 image and all low-b diffusion-weighted volumes.

**Output metrics:**
- Fractional anisotropy (FA)
- Mean diffusivity (MD)
- Axial diffusivity (AD, λ₁)
- Radial diffusivity (RD, mean of λ₂ and λ₃)
- Diffusion tensor components
- Directionally-encoded color (DEC) FA map

## 4. Glymphatic Metrics

### 4.1 Perivascular Space (PVS) Mapping

PVS were identified from T1-weighted images using a tubular structure enhancement approach:

1. **Input Preparation**: The skull-stripped brain volume (brain.mgz) from FreeSurfer was converted to NIfTI format.

2. **Denoising**: Adaptive non-local means (ANLM) denoising was applied using DIPY's `nlmeans` function (Garyfallidis et al., 2014) with Marchenko-Pastur noise estimation. Parameters: `patch_radius=1`, `block_radius=5`, `rician=True` (appropriate for magnitude MR images).

3. **Frangi Tubular Filtering**: Tubular structures were enhanced using QIT's `VolumeFilterFrangi` command (Cabeen et al., 2018), based on the method of Frangi et al. (1998). Multi-scale analysis was performed from 0.1 to 5.0 mm with the `--dark` flag to detect hypointense tubular structures characteristic of PVS on T1-weighted images.

4. **White Matter Mask Generation**: A white matter mask was created using MRtrix3's `5ttgen hsvs` (Hybrid Surface and Volume Segmentation; Smith et al., 2020) with FreeSurfer input. White matter was extracted from the 5TT image (volume index 2) and binarized at threshold 0.5.

5. **Cerebellum Exclusion**: Cerebellar regions were excluded from the white matter mask using FreeSurfer aseg labels: left/right cerebellum white matter (labels 7, 46) and cortex (labels 8, 47). This exclusion is enabled by default (configurable via `analyze_t1.pvs.exclude_cerebellum`).

6. **Thresholding**: The Frangi-filtered image was masked to white matter and thresholded to generate a binary PVS map. By default, an interquartile range (IQR) based threshold was computed: threshold = Q3 + 1.5 × IQR, where Q1 and Q3 are the 25th and 75th percentiles of masked voxel values. A fixed threshold can alternatively be specified (configurable via `analyze_t1.pvs.threshold`).

### 4.2 Free Water Elimination (FWE)

Free water elimination was performed using DIPY's `FreeWaterTensorModel` (Pasternak et al., 2009; Garyfallidis et al., 2014). This bi-tensor model separates the diffusion signal into tissue and free water compartments.

**Requirements:**
- Multi-shell DWI data (≥2 non-zero b-value shells)

**Model:**
The signal is modeled as a weighted sum of tissue and isotropic free water compartments, where the free water diffusivity is fixed at 3.0 × 10⁻³ mm²/s (diffusivity of free water at body temperature).

**Output metrics:**
- FW-corrected FA (FW_FA.nii.gz)
- FW-corrected MD (FW_MD.nii.gz)
- FW-corrected AD (FW_AD.nii.gz)
- FW-corrected RD (FW_RD.nii.gz)
- Free water fraction (FW_F.nii.gz)

### 4.3 Tissue Tensor Imaging (TTI)

Tissue tensor imaging was performed using QIT's `VolumeBiTensorFit` command (Cabeen et al., 2018), implementing a bi-tensor model with anisotropic tissue and isotropic free water compartments.

**Requirements:**
- Multi-shell DWI data (≥2 non-zero b-value shells)

**Parameters:**
- Method: Anisotropic (configurable via `analyze_dwi.tti.method`)
- Default shells: 0, 1500, 3000 s/mm² (configurable via `analyze_dwi.tti.shells`)
- Cost function: RMSE (root mean squared error)

**Output:**
- BiTensor model fit (Result.bti)

### 4.4 ALPS Index (Diffusion Along Perivascular Spaces)

The ALPS index (Taoka et al., 2017) was calculated to assess diffusivity along perivascular spaces in the projection and association fiber regions at the level of the lateral ventricles. ALPS implementation based on in-house code by HeatherHsu (v1.0, 2021).

**Requirements:**
- A shell between b = 700 and 1600 s/mm². Outside 800 to 1200 s/mm² a warning is given, because the index depends on the b-value; values from different b-values should not be compared. Note that iDIO fits the tensor only to shells up to b = 1500 s/mm².
- The JHU atlas of the local FSL installation (`$FSLDIR/data/atlases/JHU`)

**Processing steps:**

1. **DTI Tensor Preparation**: The FSL-format diffusion tensor was converted to an ANTs tensor image using `ImageMath` (`ComponentTo3DTensor`).

2. **Registration to Standard Space**: The FA map was registered to FSL's JHU-ICBM-FA-2mm template using ANTs' `antsRegistrationSyNQuick.sh` (rigid, affine and SyN). The resulting transformations were applied to both the FA map and the full diffusion tensor with `antsApplyTransforms`.

3. **ROI Definition**: Four ROIs were taken from the JHU ICBM-DTI-81 white matter labels (`JHU-ICBM-labels-2mm`), restricted to five axial slices:

   | ROI | Tracts | JHU labels | MNI z (slice centers) | Voxels (2 mm) |
   |-----|--------|------------|-----------------------|---------------|
   | Left projection | Superior + posterior corona radiata | 26, 28 | 24 to 32 mm | 675 |
   | Left association | Superior longitudinal fasciculus | 42 | 24 to 32 mm | 451 |
   | Right projection | Superior + posterior corona radiata | 25, 27 | 24 to 32 mm | 662 |
   | Right association | Superior longitudinal fasciculus | 41 | 24 to 32 mm | 448 |

4. **FA Masking**: Only voxels with FA > 0.2 in template space were included, to restrict the analysis to white matter.

5. **ALPS Calculation**: For each hemisphere, the ALPS index was computed as:

   ALPS = mean(Dxx_proj, Dxx_assoc) / mean(Dyy_proj, Dzz_assoc)

   where Dxx, Dyy and Dzz are the diffusivities along the x (left-right), y (anterior-posterior) and z (inferior-superior) axes, and each mean is taken over the pooled voxels of both ROIs.

**Difference from Taoka et al. (2017):** The original method uses small ROIs placed on the projection and association fibers next to the lateral ventricle body. Here the ROIs are fixed, atlas-based and much larger: they cover whole tract sections over 10 mm in z and both hemispheres. They need no manual placement, but they also include voxels where the perivascular spaces do not run along x. In addition, voxels are pooled, so the larger projection ROI has more weight than the association ROI. Absolute values are therefore not interchangeable with those from small ROIs.

**Limitation (ANTs version):** `antsApplyTransforms` rotates tensors into the template axes only since ANTs 2.6.1, and version 2.6.1 itself writes empty tensor images. Use ANTs 2.6.2 or later. With older versions the tensors are moved but not rotated, so that x, y and z are the axes of the native image. This changes the index. Use one ANTs version for the whole study, and report it.

**Output:**
- `ALPS_index.csv`: one row with ALPS_L, ALPS_R, ALPS_mean, the FA threshold, and for each ROI the number of voxels used and the mean Dxx, Dyy and Dzz (mm²/s)
- `roi_*.nii.gz`: the four ROI masks in template space, for inspection
- `template_fa.nii.gz` and `template_tensor.nii.gz`: FA and tensor in template space

## 5. Quality Control

Quality control metrics were generated at multiple pipeline stages:

- **Eddy QC**: FSL's `eddy_quad` generated comprehensive quality metrics including motion parameters, outlier statistics, and CNR maps.
- **Subject Validation**: Prior to analysis, subjects were validated for data compatibility including minimum diffusion directions (≥6 for DTI), shell requirements for multi-shell analyses, and presence of required b-value ranges.

## Software Versions

| Software | Minimum Version | Purpose |
|----------|-----------------|---------|
| FSL | 6.0+ | Preprocessing (eddy, topup, dtifit, flirt, bet), JHU atlas for ALPS |
| MRtrix3 | 3.0+ | Denoising, Gibbs removal, 5TT segmentation |
| ANTs | 2.0+ (2.6.2+ for ALPS) | Bias correction, brain extraction, registration |
| FreeSurfer | 7.0+ | Cortical reconstruction, segmentation |
| DIPY | 1.5+ | FWE, ANLM denoising |
| QIT | latest | Frangi filter, TTI |
| dcm2niix | 1.0+ | DICOM conversion |

## References

```bibtex
@article{andersson2003susceptibility,
  title={How to correct susceptibility distortions in spin-echo echo-planar images: application to diffusion tensor imaging},
  author={Andersson, Jesper L. R. and Skare, Stefan and Ashburner, John},
  journal={NeuroImage},
  volume={20},
  number={2},
  pages={870--888},
  year={2003},
  publisher={Elsevier}
}

@article{andersson2016eddy,
  title={An integrated approach to correction for off-resonance effects and subject movement in diffusion MR imaging},
  author={Andersson, Jesper L. R. and Sotiropoulos, Stamatios N.},
  journal={NeuroImage},
  volume={125},
  pages={1063--1078},
  year={2016},
  publisher={Elsevier}
}

@article{avants2011ants,
  title={A reproducible evaluation of ANTs similarity metric performance in brain image registration},
  author={Avants, Brian B. and Tustison, Nicholas J. and Song, Gang and Cook, Philip A. and Klein, Arno and Gee, James C.},
  journal={NeuroImage},
  volume={54},
  number={3},
  pages={2033--2044},
  year={2011},
  publisher={Elsevier}
}

@inproceedings{cabeen2018qit,
  title={Quantitative Imaging Toolkit: Software for Interactive 3D Visualization, Data Exploration, and Computational Analysis of Neuroimaging Datasets},
  author={Cabeen, Ryan P. and Laidlaw, David H. and Toga, Arthur W.},
  booktitle={ISMRM Annual Meeting},
  year={2018}
}

@article{desikan2006atlas,
  title={An automated labeling system for subdividing the human cerebral cortex on MRI scans into gyral based regions of interest},
  author={Desikan, Rahul S. and S{\'e}gonne, Florent and Fischl, Bruce and Quinn, Brian T. and Dickerson, Bradford C. and Blacker, Deborah and Buckner, Randy L. and Dale, Anders M. and Maguire, R. Paul and Hyman, Bradley T. and Albert, Marilyn S. and Killiany, Ronald J.},
  journal={NeuroImage},
  volume={31},
  number={3},
  pages={968--980},
  year={2006},
  publisher={Elsevier}
}

@article{fischl2012freesurfer,
  title={FreeSurfer},
  author={Fischl, Bruce},
  journal={NeuroImage},
  volume={62},
  number={2},
  pages={774--781},
  year={2012},
  publisher={Elsevier}
}

@article{frangi1998multiscale,
  title={Multiscale vessel enhancement filtering},
  author={Frangi, Alejandro F. and Niessen, Wiro J. and Vincken, Koen L. and Viergever, Max A.},
  journal={Medical Image Computing and Computer-Assisted Intervention},
  pages={130--137},
  year={1998},
  publisher={Springer}
}

@article{garyfallidis2014dipy,
  title={Dipy, a library for the analysis of diffusion MRI data},
  author={Garyfallidis, Eleftherios and Brett, Matthew and Amirbekian, Bagrat and Rokem, Ariel and van der Walt, Stefan and Descoteaux, Maxime and Nimmo-Smith, Ian and Dipy Contributors},
  journal={Frontiers in Neuroinformatics},
  volume={8},
  pages={8},
  year={2014},
  publisher={Frontiers}
}

@article{greve2009bbr,
  title={Accurate and robust brain image alignment using boundary-based registration},
  author={Greve, Douglas N. and Fischl, Bruce},
  journal={NeuroImage},
  volume={48},
  number={1},
  pages={63--72},
  year={2009},
  publisher={Elsevier}
}

@article{jenkinson2012fsl,
  title={FSL},
  author={Jenkinson, Mark and Beckmann, Christian F. and Behrens, Timothy E. J. and Woolrich, Mark W. and Smith, Stephen M.},
  journal={NeuroImage},
  volume={62},
  number={2},
  pages={782--790},
  year={2012},
  publisher={Elsevier}
}

@article{kellner2016gibbs,
  title={Gibbs-ringing artifact removal based on local subvoxel-shifts},
  author={Kellner, Elias and Dhital, Bibek and Kiselev, Valerij G. and Reisert, Marco},
  journal={Magnetic Resonance in Medicine},
  volume={76},
  number={5},
  pages={1574--1581},
  year={2016},
  publisher={Wiley}
}

@article{li2016dcm2niix,
  title={The first step for neuroimaging data analysis: DICOM to NIfTI conversion},
  author={Li, Xiangrui and Morgan, Paul S. and Ashburner, John and Smith, Jolinda and Rorden, Christopher},
  journal={Journal of Neuroscience Methods},
  volume={264},
  pages={47--56},
  year={2016},
  publisher={Elsevier}
}

@article{pasternak2009fwe,
  title={Free water elimination and mapping from diffusion MRI},
  author={Pasternak, Ofer and Sochen, Nir and Gur, Yaniv and Intrator, Nathan and Assaf, Yaniv},
  journal={Magnetic Resonance in Medicine},
  volume={62},
  number={3},
  pages={717--730},
  year={2009},
  publisher={Wiley}
}

@article{smith2020hsvs,
  title={Anatomically-constrained tractography: Improved diffusion MRI streamlines tractography through effective use of anatomical information},
  author={Smith, Robert E. and Tournier, Jacques-Donald and Calamante, Fernando and Connelly, Alan},
  journal={NeuroImage},
  volume={62},
  number={3},
  pages={1924--1938},
  year={2012},
  publisher={Elsevier}
}

@article{taoka2017alps,
  title={Evaluation of glymphatic system activity with the diffusion MR technique: diffusion tensor image analysis along the perivascular space (DTI-ALPS) in Alzheimer's disease cases},
  author={Taoka, Toshiaki and Masutani, Yoshitaka and Kawai, Hisashi and Nakane, Toshiki and Matsuoka, Kiwamu and Yasuno, Fumihiko and Kishimoto, Toshifumi and Naganawa, Shinji},
  journal={Japanese Journal of Radiology},
  volume={35},
  number={4},
  pages={172--178},
  year={2017},
  publisher={Springer}
}

@article{tournier2019mrtrix3,
  title={MRtrix3: A fast, flexible and open software framework for medical image processing and visualisation},
  author={Tournier, J-Donald and Smith, Robert and Raffelt, David and Tabbara, Rami and Dhollander, Thijs and Pietsch, Maximilian and Christiaens, Daan and Jeurissen, Ben and Yeh, Chun-Hung and Connelly, Alan},
  journal={NeuroImage},
  volume={202},
  pages={116137},
  year={2019},
  publisher={Elsevier}
}

@article{tustison2010n4,
  title={N4ITK: improved N3 bias correction},
  author={Tustison, Nicholas J. and Avants, Brian B. and Cook, Philip A. and Zheng, Yuanjie and Egan, Alexander and Yushkevich, Paul A. and Gee, James C.},
  journal={IEEE Transactions on Medical Imaging},
  volume={29},
  number={6},
  pages={1310--1320},
  year={2010},
  publisher={IEEE}
}

@article{veraart2016denoising,
  title={Denoising of diffusion MRI using random matrix theory},
  author={Veraart, Jelle and Novikov, Dmitry S. and Christiaens, Daan and Ades-Aron, Benjamin and Sijbers, Jan and Fieremans, Els},
  journal={NeuroImage},
  volume={142},
  pages={394--406},
  year={2016},
  publisher={Elsevier}
}
```


