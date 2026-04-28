#!/usr/bin/env bash
# Download GroundingDINO and SAM2 checkpoints.
# Usage: bash scripts/download_checkpoints.sh [--gdino-only] [--sam2-only]
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"
CKPT_DIR="$ROOT/checkpoints"
SAM2_CKPT_DIR="$ROOT/sam2/checkpoints"

mkdir -p "$CKPT_DIR"
mkdir -p "$SAM2_CKPT_DIR"

GDINO_ONLY=false
SAM2_ONLY=false

for arg in "$@"; do
    case "$arg" in
        --gdino-only) GDINO_ONLY=true ;;
        --sam2-only)  SAM2_ONLY=true ;;
    esac
done

# -------- GroundingDINO SwinT checkpoint --------
if [ "$SAM2_ONLY" = false ]; then
    GDINO_CKPT="$CKPT_DIR/groundingdino_swint_ogc.pth"
    if [ -f "$GDINO_CKPT" ]; then
        echo "[SKIP] GroundingDINO checkpoint already exists: $GDINO_CKPT"
    else
        echo "===> Downloading GroundingDINO SwinT checkpoint (~700 MB) ..."
        GDINO_URL="https://huggingface.co/ShilongLiu/GroundingDINO/resolve/main/groundingdino_swint_ogc.pth"
        if command -v wget &>/dev/null; then
            wget -q --show-progress -O "$GDINO_CKPT" "$GDINO_URL"
        else
            curl -L --progress-bar -o "$GDINO_CKPT" "$GDINO_URL"
        fi
        echo "[OK] Saved to $GDINO_CKPT"
    fi
fi

# -------- SAM 2.1 hiera_small checkpoint --------
if [ "$GDINO_ONLY" = false ]; then
    SAM2_CKPT="$SAM2_CKPT_DIR/sam2.1_hiera_small.pt"
    if [ -f "$SAM2_CKPT" ]; then
        echo "[SKIP] SAM2 checkpoint already exists: $SAM2_CKPT"
    else
        echo "===> Downloading SAM 2.1 hiera_small checkpoint (~160 MB) ..."
        SAM2_URL="https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt"
        if command -v wget &>/dev/null; then
            wget -q --show-progress -O "$SAM2_CKPT" "$SAM2_URL"
        else
            curl -L --progress-bar -o "$SAM2_CKPT" "$SAM2_URL"
        fi
        echo "[OK] Saved to $SAM2_CKPT"
    fi
fi

echo ""
echo "===> Checkpoints ready!"
echo "  GroundingDINO : $CKPT_DIR/groundingdino_swint_ogc.pth"
echo "  SAM2          : $SAM2_CKPT_DIR/sam2.1_hiera_small.pt"
