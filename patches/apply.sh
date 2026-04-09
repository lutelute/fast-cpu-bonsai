#!/bin/bash
# Apply AVX2 Q1_0 kernel patch to PrismML's llama.cpp fork.
#
# Usage:
#   cd /path/to/PrismML-llama.cpp
#   bash /path/to/fast-cpu-bonsai/patches/apply.sh
#
# Idempotent: safe to run multiple times.

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PATCH_DIR="$SCRIPT_DIR"
KERNEL_DIR="$SCRIPT_DIR/../kernels"
TARGET="ggml/src/ggml-cpu/arch/x86/quants.c"

if [ ! -f "$TARGET" ]; then
    echo "ERROR: $TARGET not found."
    echo "Run this script from the root of a PrismML llama.cpp checkout."
    exit 1
fi

# Check if already patched
if grep -q "fast-cpu-bonsai" "$TARGET" 2>/dev/null; then
    echo "Already patched. Skipping."
    exit 0
fi

# Backup
cp "$TARGET" "${TARGET}.bak"
echo "Backed up to ${TARGET}.bak"

# Apply via Python (handles multi-line replacement reliably)
python3 "$PATCH_DIR/patch_v7.py" "$TARGET"

echo "Patched successfully. Rebuild with:"
echo "  cmake --build build --config Release -j\$(nproc)"
