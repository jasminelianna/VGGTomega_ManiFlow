#!/usr/bin/env bash
set -euo pipefail

REPO="/home/cartin/workspaces/VGGT_ManiFlow_Perception/ManiFlow"
BASE_ZARR="/home/cartin/workspaces/ManiFlow_Policy/zarr/vanilla_action_4096_ycrop_rgb_newfolder.zarr"
VGGT_ZARR="/media/cartin/T7 Shield/vggt_omega_outputs_newfolder/aligned_scene_tokens_clean_abs.zarr"
RUN_ROOT="/media/cartin/T7 Shield/maniflow_training"
STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="$RUN_ROOT/ckpt3_fps512_rgb_vggt_absolute_$STAMP"
SMOKE_DIR="$RUN_ROOT/preflight_ckpt3_$STAMP"
CONFIG="maniflow_pointcloud_policy_cable_fps512_vggt"

for path in "$REPO" "$BASE_ZARR" "$VGGT_ZARR"; do
  if [[ ! -e "$path" ]]; then
    echo "MISSING: $path" >&2
    exit 1
  fi
done

cd "$REPO"
mkdir -p "$RUN_DIR" "$SMOKE_DIR"

conda run --no-capture-output -n maniflow python - <<'PY'
from pathlib import Path
import numpy as np
import zarr

base_path = Path("/home/cartin/workspaces/ManiFlow_Policy/zarr/vanilla_action_4096_ycrop_rgb_newfolder.zarr")
vggt_path = Path("/media/cartin/T7 Shield/vggt_omega_outputs_newfolder/aligned_scene_tokens_clean_abs.zarr")
config_path = Path("maniflow/config/robotwin_task/cable_disentangle_fps512_rgb_vggt.yaml")
policy_path = Path("maniflow/config/maniflow_pointcloud_policy_cable_fps512_vggt.yaml")

base = zarr.open_group(str(base_path), mode="r")
vggt = zarr.open_group(str(vggt_path), mode="r")

def arr(root, *keys):
    for key in keys:
        try:
            return root[key]
        except Exception:
            pass
    raise KeyError(keys)

action = arr(base, "data/action", "action")
pc = arr(base, "data/point_cloud", "point_cloud")
tokens = vggt["data/vggt_scene_tokens"]
ends = arr(base, "meta/episode_ends", "episode_ends", "data/episode_ends")

assert action.shape == (16724, 14), action.shape
assert pc.shape == (16724, 4096, 6), pc.shape
assert tokens.shape == (16724, 16, 2048), tokens.shape
assert len(ends) == 100, len(ends)
probe = np.asarray(tokens[:8], dtype=np.float32)
assert np.isfinite(probe).all()
assert float(probe.std()) > 1e-6

task_text = config_path.read_text()
policy_text = policy_path.read_text()
required_task = [
    str(base_path),
    str(vggt_path),
    "shape: [4096, 6]",
    "shape: [16, 2048]",
]
required_policy = [
    "visual_cond_len: 528",
    "use_vggt_scene_tokens: true",
    "vggt_token_dim: 2048",
    "use_pc_color: true",
    "num_points: 512",
]
for item in required_task:
    assert item in task_text, f"Missing from task config: {item}"
for item in required_policy:
    assert item in policy_text, f"Missing from policy config: {item}"

print("CKPT3 DATA/CONFIG PREFLIGHT PASSED")
print("point cloud:", pc.shape, "-> FPS512")
print("VGGT tokens:", tokens.shape)
print("visual sequence per observation: 512 + 16 = 528")
PY

# One forward/backward training smoke test. Full training starts only if this succeeds.
conda run --no-capture-output -n maniflow \
  python -u maniflow/workspace/train_maniflow_robotwin_transformer_workspace.py \
  --config-name="$CONFIG" \
  dataloader.batch_size=16 \
  val_dataloader.batch_size=16 \
  dataloader.num_workers=0 \
  val_dataloader.num_workers=0 \
  dataloader.persistent_workers=false \
  val_dataloader.persistent_workers=false \
  training.resume=false \
  training.num_epochs=1 \
  training.max_train_steps=1 \
  training.max_val_steps=1 \
  training.rollout_every=999999 \
  training.checkpoint_every=999999 \
  training.sample_every=999999 \
  training.val_every=1 \
  logging.mode=offline \
  checkpoint.save_ckpt=false \
  checkpoint.save_last_ckpt=false \
  hydra.run.dir="$SMOKE_DIR" \
  > "$SMOKE_DIR/smoke.log" 2>&1

echo "CKPT3 MODEL SMOKE TEST PASSED"

CMD=(
  conda run --no-capture-output -n maniflow
  python -u maniflow/workspace/train_maniflow_robotwin_transformer_workspace.py
  --config-name="$CONFIG"
  dataloader.batch_size=16
  val_dataloader.batch_size=16
  dataloader.num_workers=4
  val_dataloader.num_workers=4
  dataloader.persistent_workers=true
  val_dataloader.persistent_workers=true
  training.resume=false
  training.num_epochs=245
  training.max_train_steps=null
  training.max_val_steps=null
  training.rollout_every=999999
  training.checkpoint_every=10
  training.sample_every=999999
  training.val_every=10
  logging.mode=offline
  checkpoint.save_ckpt=true
  checkpoint.save_last_ckpt=true
  hydra.run.dir="$RUN_DIR"
)

printf '%q ' "${CMD[@]}" > "$RUN_DIR/launch_command.txt"
printf '\n' >> "$RUN_DIR/launch_command.txt"
echo "$RUN_DIR" | tee "$REPO/current_ckpt3_run.txt" > /dev/null

nohup "${CMD[@]}" > "$RUN_DIR/nohup.log" 2>&1 &
PID=$!
echo "$PID" | tee "$RUN_DIR/pid.txt" > /dev/null

cat <<EOF
========== CKPT3 TRAINING LAUNCHED ==========
PID:      $PID
RUN_DIR:  $RUN_DIR
LOG:      $RUN_DIR/nohup.log

Watch with:
  tail -f "$RUN_DIR/nohup.log"
EOF
