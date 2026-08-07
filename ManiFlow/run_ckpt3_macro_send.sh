#!/usr/bin/env bash
set -eo pipefail

REPO="/home/cartin/workspaces/VGGT_ManiFlow_Perception/ManiFlow"
RUN_DIR="/media/cartin/T7 Shield/maniflow_training/ckpt3_fps512_rgb_vggt_absolute_20260727_142656"
BEST="$RUN_DIR/checkpoints/best.ckpt"
SCRIPT="$REPO/deploy_fps512_rgb_vggt_ckpt3.py"

echo "This will physically execute ONE five-point macro-motion chunk."
echo "Maximum arm change is limited to 0.005 rad per joint per point."
read -r -p "Type RUN_MACRO_CHUNK to continue: " CONFIRM

if [[ "$CONFIRM" != "RUN_MACRO_CHUNK" ]]; then
    echo "Cancelled."
    exit 2
fi

cd "$REPO"

echo \
"8568ac9b5d1bc831ef51de0f6c8eebf2e9406dafee2b718176bec995af63d3b7  $BEST" \
| sha256sum -c -

set +u
source /opt/ros/humble/setup.bash
set -u

exec conda run --no-capture-output -n maniflow \
python -u "$SCRIPT" \
  --checkpoint "$BEST" \
  --duration 8 \
  --max-cycles 1 \
  --rate-hz 0.5 \
  --chunk-steps 5 \
  --point-period 0.10 \
  --max-step-rad 0.005 \
  --max-gripper-step 0.05 \
  --max-raw-jump-rad 0.05 \
  --home-tolerance-rad 0.10 \
  --max-state-drift-rad 0.015 \
  --report-every 1 \
  --send \
  --confirm SEND_FULL_MANIFLOW_14D
