#!/usr/bin/env bash
# Setup script for vnc-texture project
# Usage: bash scripts/setup_env.sh
# Requirements: conda env 'vnc' must already exist.
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"

echo "===> [1/4] Activating conda env 'vnc' ..."
# Source conda so 'conda activate' works in script
CONDA_BASE="$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate vnc

echo "===> [2/4] Installing project requirements ..."
pip install -r "$ROOT/requirements.txt"

echo "===> [3/4] Installing GroundingDINO from local folder ..."
# Note: requires CUDA toolkit for the C++ extension.
# If CUDA is not available, install without the custom op.
pushd "$ROOT/GroundingDINO" > /dev/null
pip install -e . --no-build-isolation || {
    echo "[WARN] GroundingDINO C++ build failed. Trying CPU-only (no CUDA extension)."
    pip install -e . --no-build-isolation --no-deps
}
popd > /dev/null

echo "===> [4/4] Installing SAM2 from local folder ..."
pushd "$ROOT/sam2" > /dev/null
pip install -e . --no-build-isolation || {
    echo "[WARN] SAM2 CUDA extension build failed. Continuing without it."
    SAM2_BUILD_CUDA=0 pip install -e . --no-build-isolation
}
popd > /dev/null

echo ""
echo "===> Setup complete! Next steps:"
echo "     1. Download checkpoints:  bash scripts/download_checkpoints.sh"
echo "     2. Download dataset:      python scripts/download_dataset.py"
echo "     3. Extract textures:      python scripts/extract_textures.py --help"
