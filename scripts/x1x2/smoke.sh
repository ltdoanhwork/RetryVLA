#!/usr/bin/env bash
# X1 / X2 smoke (2026-12-04): mix load + 4 val scenes; X2 with 4 triggered episodes. Output under runs/goal_rsi/_x_smoke.
cd /pfss/mlde/workspaces/mlde_wsp_IAS_SAMMerge/RetryVLA; source env/activate.sh >/dev/null 2>&1
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=$1 MUJOCO_EGL_DEVICE_ID=$1 TMPDIR=/tmp
O=runs/goal_rsi/_x_smoke; rm -rf $O; mkdir -p $O
python -m retryvla.eval.eval_goal --ckpt runs/goal_rsi/orig_s7/ckpt_02000 --mix runs/goal_rsi/g2physns_wm_s7/ckpt_02000:0.5 \
  --split val --workers 4 --max_jobs 4 --out $O/x1_val 2>&1 | grep -E "wise|successes|Error|error" | tail -5
python -m retryvla.eval.eval_goal_switch --orig runs/goal_rsi/orig_s7/ckpt_02000 --p_ckpt runs/goal_rsi/orig_s7/ckpt_02000 \
  --p_name reroll --trigger T1 --out $O/x2 --workers 4 --max_jobs 4 2>&1 | grep -E "x2|sr_switch|Error|error" | tail -5
echo SMOKE_DONE
