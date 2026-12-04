#!/usr/bin/env bash
# envcheck on one GPU of a multi-GPU shell (envcheck.sh itself does not pin the GPU / EGL device).
# usage (via det shell open <id> --): envcheck_gpu.sh <gpu>
export CUDA_VISIBLE_DEVICES=$1 MUJOCO_EGL_DEVICE_ID=$1 TMPDIR=/tmp
echo "GPU $1 host=$(hostname) nproc=$(nproc)"
bash /pfss/mlde/workspaces/mlde_wsp_IAS_SAMMerge/RetryVLA/scripts/shells/envcheck.sh
