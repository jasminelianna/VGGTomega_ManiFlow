#!/usr/bin/env bash
set -eo pipefail

SCRIPT="/home/cartin/workspaces/VGGT_ManiFlow_Perception/ManiFlow/deploy_fps512_rgb_vggt_ckpt3.py"

if [[ $# -ne 1 ]]; then
    echo "Usage:"
    echo "  bash run_deploy_ckpt3_dry.sh /path/to/checkpoint3.ckpt"
    exit 2
fi

CHECKPOINT="$1"

if [[ ! -f "$CHECKPOINT" ]]; then
    echo "Checkpoint not found: $CHECKPOINT"
    exit 3
fi

set +u
source /opt/ros/humble/setup.bash
set -u

exec conda run --no-capture-output -n maniflow \
    python -u "$SCRIPT" \
    --checkpoint "$CHECKPOINT" \
    --duration 10 \
    --max-cycles 2
