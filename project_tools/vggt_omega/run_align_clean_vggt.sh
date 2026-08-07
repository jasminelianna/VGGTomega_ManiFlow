#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/cartin/workspaces/VGGT_ManiFlow_Perception"
BASE_ZARR="/home/cartin/workspaces/ManiFlow_Policy/zarr/vanilla_action_4096_ycrop_rgb_newfolder.zarr"
VGGT_ROOT="/media/cartin/T7 Shield/vggt_omega_outputs_newfolder"
OUT_ZARR="$VGGT_ROOT/aligned_scene_tokens_clean_abs.zarr"

exec conda run --no-capture-output -n maniflow \
  python -u "$ROOT/project_tools/vggt_omega/align_vggt_to_clean_zarr.py" \
  --base-zarr "$BASE_ZARR" \
  --vggt-output-root "$VGGT_ROOT" \
  --output-zarr "$OUT_ZARR" \
  --max-lag-ms 100 \
  --overwrite
