#!/bin/bash
##
## Wrapper around a PVSMapping (Frangi) pipeline. Point PVSMAPPING_LIB at your
## Diffusion Toolbox "PVSMapping/lib" directory (atlases + MATLAB helpers).
##
## Differences from a standalone PVSMapping run:
##   - Reads FREESURFER_HOME from the calling environment instead of an
##     absolute path baked into the script.
##   - Skips the Freesurfer_Seg.sh / recon-all step. Caller supplies a
##     completed FreeSurfer recon directory via -recon.
##   - Otherwise the same step-for-step logic so a calibrated threshold
##     (after Frangi_threshold.m's normalisation) behaves identically.
##
## Usage:
##   run_pvsmapping.sh -recon <fs_recon_dir> -o <output_dir> [-thr <int>] [-threads <int>]
##

Usage(){
    cat <<EOF
Usage: run_pvsmapping.sh -recon <fs_recon_dir> -o <output_dir> [-thr <int>] [-threads <int>]
Required:
    -recon      Existing FreeSurfer recon-all output directory
    -o          Output directory
Optional:
    -thr        Threshold (default: IQR-based)
    -threads    Threads (default: 1)
EOF
    exit 1
}

recon_dir=
output_dir=
threshold=
threads=1

while [[ "$#" -gt 0 ]]; do
    case "$1" in
        -recon) recon_dir="$2"; shift ;;
        -o) output_dir="$2"; shift ;;
        -thr) threshold="$2"; shift ;;
        -threads) threads="$2"; shift ;;
        -h|--help) Usage ;;
        *) echo "Unknown parameter: $1"; exit 1 ;;
    esac
    shift
done

if [ -z "$recon_dir" ] || [ -z "$output_dir" ]; then
    echo "Error: -recon and -o are required"
    Usage
fi
if [ ! -d "$recon_dir/mri" ]; then
    echo "Error: $recon_dir does not look like a FreeSurfer recon dir (missing mri/)"
    exit 1
fi
if [ -z "$FREESURFER_HOME" ] || [ ! -d "$FREESURFER_HOME" ]; then
    echo "Error: FREESURFER_HOME is unset or invalid: '$FREESURFER_HOME'"
    exit 1
fi
source "$FREESURFER_HOME/SetUpFreeSurfer.sh"

# Reference the canonical lib dir for atlases + matlab helpers
PVSM_LIB="${PVSMAPPING_LIB:?Set PVSMAPPING_LIB to your Diffusion Toolbox PVSMapping/lib directory}"
if [ ! -d "$PVSM_LIB" ]; then
    echo "Error: PVSMapping lib dir not found at $PVSM_LIB"
    exit 1
fi

mkdir -p "$output_dir"
cd "$output_dir" || exit 1

# Symlink the existing recon dir as ./recon (the script expects ./recon/...)
if [ ! -e "./recon" ]; then
    ln -s "$recon_dir" ./recon
fi

set -e
set -u

# Preprocessed T1w
mrconvert ./recon/mri/brain.mgz T1w.nii -force

# ANLM filter denoising (MATLAB via the canonical lib)
DATA_DIR="$output_dir"
MATLAB_CMD_Denoise="addpath('${PVSM_LIB}'); Pre_S0_denoise('${DATA_DIR}','${PVSM_LIB}'); exit;"
matlab -nodisplay -nosplash -nodesktop -r "${MATLAB_CMD_Denoise}"

# Frangi Filter (T1-only path; no T2 in this study)
qit VolumeFilterFrangi --input T1w_denoised.nii --low 0.1 --high 5 --threads $threads --dark --output FrangiTube.nii.gz

# 5tt + WM/Sub masks
5ttgen hsvs -nocrop "$output_dir/recon" 5tt.nii.gz -nocleanup -nthreads $threads -scratch ./T1tmp/ -quiet
fslroi 5tt.nii.gz 5tt_WM.nii.gz 2 1
fslroi 5tt.nii.gz 5tt_Sub.nii.gz 1 1
fslmaths 5tt_WM.nii.gz -thr 1 -bin WM_FS_temp.nii.gz
fslmaths 5tt_Sub.nii.gz -thr 0 -bin Sub_FS_temp.nii.gz

# aseg-derived ventricle exclusion
mrconvert ./recon/mri/aseg.mgz "$output_dir/aseg.nii.gz" -force
fslmaths aseg.nii.gz -thr 3 -uthr 5 -bin left_ventricle.nii.gz
fslmaths aseg.nii.gz -thr 42 -uthr 44 -bin right_ventricle.nii.gz
fslmaths aseg.nii.gz -thr 75.8 -bin ven_1.nii.gz
fslmaths aseg.nii.gz -thr 10.8 -uthr 11.1 -bin ven_2.nii.gz
fslmaths aseg.nii.gz -thr 49.8 -uthr 50.1 -bin ven_3.nii.gz
fslmaths aseg.nii.gz -thr 53 -uthr 54 -bin r_hipp.nii.gz
fslmaths aseg.nii.gz -thr 17 -uthr 18 -bin l_hipp.nii.gz
fslmaths aseg.nii.gz -thr 23.9 -uthr 24.1 -bin mid_mask.nii.gz
fslmaths aseg.nii.gz -bin aseg_mask.nii.gz
fslmaths left_ventricle.nii.gz -add right_ventricle.nii.gz -add mid_mask.nii.gz -add ven_1.nii.gz -add ven_2.nii.gz -add ven_3.nii.gz -add r_hipp.nii.gz -add l_hipp.nii.gz -bin Ventricle.nii.gz
fslmaths Ventricle.nii.gz -sub 1 -mul -1 -bin Ventricle_FS.nii.gz
fslmaths WM_FS_temp.nii.gz -add Sub_FS_temp.nii.gz -mul Ventricle_FS.nii.gz -mul aseg_mask.nii.gz -bin WM_FS.nii.gz

target_strides=$(mrinfo T1w.nii -stride | tr -d '[]')
mrconvert WM_FS.nii.gz WM_FS.nii.gz -stride "$target_strides" -force

# Arterial atlas warp into T1 space
mri_vol2vol --mov "${PVSM_LIB}/Atlas_MNI152/Atlas_182_MNI152/ArterialAtlas.nii" \
            --targ T1w.nii \
            --o ArterialAtlas.nii.gz \
            --regheader
antsRegistrationSyNQuick.sh -d 3 -f T1w_denoised.nii -m ArterialAtlas.nii.gz -o T1Atlas_ -n $threads

# Atlas-derived masks (cortical + subcortical) — Level-1 labels in T1Atlas_Warped
fslmaths T1Atlas_Warped.nii.gz -uthr 22.9 -bin T1_Atlas_mask.nii.gz
fslmaths T1Atlas_Warped.nii.gz -uthr 22 -thr 20.8 -bin Atlas_mask_11.nii.gz
fslmaths T1Atlas_Warped.nii.gz -uthr 6.1 -thr 5 -bin Atlas_mask_12.nii.gz
fslmaths Atlas_mask_11.nii.gz -add Atlas_mask_12.nii.gz -bin T1_Atlas_mask_Sub.nii.gz

# WM area = WM_FS ∩ cortical atlas
fslmaths WM_FS.nii.gz -mul T1_Atlas_mask.nii.gz -bin WM_area.nii.gz
fslmaths WM_FS.nii.gz -mul T1_Atlas_mask_Sub.nii.gz -bin Sub_area.nii.gz

# Apply WM area to Frangi
fslmaths FrangiTube.nii.gz -mul WM_area.nii.gz FrangiTube_Seged.nii.gz

# Threshold + connected-component filter (MATLAB).
# Frangi_threshold.m / Frangi_IQR.m use load_untouch_nii / save_untouch_nii from
# a MATLAB NIfTI toolbox; add it explicitly so we don't depend on the user's
# startup.m. Prefer the QIT-bundled toolbox (handles .nii.gz transparently).
NIFTI_TB="${QIT_NIFTI_TB:-$(dirname "$(command -v qit 2>/dev/null || echo /nonexistent)")/../lib/matlab/nifti}"
if [ ! -d "$NIFTI_TB" ]; then
    echo "Error: MATLAB NIfTI toolbox not found. Set QIT_NIFTI_TB to a nifti toolbox dir."
    exit 1
fi
if [ -z "$threshold" ]; then
    echo "No threshold provided — using IQR-based default"
    MATLAB_CMD2="addpath('${NIFTI_TB}'); addpath('${PVSM_LIB}'); Frangi_IQR('${output_dir}/FrangiTube_Seged.nii.gz','${output_dir}/PVS_Mapping.nii.gz'); exit;"
    matlab -nodisplay -nosplash -nodesktop -r "${MATLAB_CMD2}"
else
    MATLAB_CMD3="addpath('${NIFTI_TB}'); addpath('${PVSM_LIB}'); Frangi_threshold('${output_dir}/FrangiTube_Seged.nii.gz','${output_dir}/PVS_Mapping.nii.gz',${threshold}); exit;"
    matlab -nodisplay -nosplash -nodesktop -r "${MATLAB_CMD3}"
fi
if [ ! -f "${output_dir}/PVS_Mapping.nii.gz" ]; then
    echo "Error: PVS_Mapping.nii.gz was not produced by the MATLAB step. Aborting."
    exit 1
fi

# Move intermediates aside, keep PVS_Mapping at top level
mkdir -p Staged_Outputs
find . -maxdepth 1 -type f ! -name 'PVS_Mapping.nii.gz' -exec mv {} Staged_Outputs/ \;
# Move the symlinked recon back out so cleanup is easy
[ -L ./recon ] && rm ./recon

echo "PVS mapping complete: $output_dir/PVS_Mapping.nii.gz"
