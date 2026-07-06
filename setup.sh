#!/bin/bash
#
# glym setup — source this file to prepare the shell environment for glym.
#
# Usage:  source setup.sh        (run from the repository root)
#
# This installs the glym package and wires up any FreeSurfer / QIT install you
# already have. It does NOT hardcode machine-specific paths — the heavy external
# tools are detected and, where possible, installed via:
#   glym setup     # download iDIO + atlases; discover tool paths
#   glym doctor    # report which required tools are present + how to install the rest
#   glym init      # generate a ready-to-run config
#

# Directory holding this script.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Locate the package: pyproject.toml sits at the repo root in the published
# layout, or under ./glym in the two-level development layout.
if [ -f "${SCRIPT_DIR}/pyproject.toml" ]; then
    PKG_DIR="${SCRIPT_DIR}"
elif [ -f "${SCRIPT_DIR}/glym/pyproject.toml" ]; then
    PKG_DIR="${SCRIPT_DIR}/glym"
else
    PKG_DIR="${SCRIPT_DIR}"
fi

# Install glym (editable) if it is not already on PATH.
if ! command -v glym &> /dev/null; then
    echo "Installing glym..."
    pip install -e "${PKG_DIR}" --quiet
fi

# iDIO home: respect an existing setting; otherwise fall back to a repo-local
# copy if present (glym setup downloads iDIO into its cache when it is not).
export iDIO_HOME="${iDIO_HOME:-${SCRIPT_DIR}/iDIO-master}"
# ALPS support directory used by iDIO/ALPS/11_regFA_CalALPS.sh.
export EA_HOME="${EA_HOME:-${iDIO_HOME}/ALPS}"

# FreeSurfer: respect an existing install and source its setup if available.
if [ -n "${FREESURFER_HOME:-}" ] && [ -f "${FREESURFER_HOME}/SetUpFreeSurfer.sh" ]; then
    source "${FREESURFER_HOME}/SetUpFreeSurfer.sh"
fi

# QIT: prepend to PATH if QIT_HOME is set.
if [ -n "${QIT_HOME:-}" ]; then
    export PATH="${QIT_HOME}/bin:${PATH}"
fi

echo "glym environment ready."
echo "Next steps:"
echo "  glym setup     # download iDIO + atlases and discover tool paths"
echo "  glym doctor    # check which required tools are installed"
echo "  glym init      # generate a config, then: glym run -c config.json"
