#!/usr/bin/env bash
# X1 / X2 (SOLUTIONS_TRAINING_2026-11-27 section 4; PLAN "X1 / X2") one job. Resumable: skips finished outputs.
# usage: x_job.sh <gpu> x1 <name> <base_ckpt> <mix 'ckptB:w,...'> <e8 0|1>
#        x_job.sh <gpu> x2 <seed> <T1|T2> <p_name> <p_ckpt>
#        x_job.sh <gpu> e8 <ckpt>
cd /pfss/mlde/workspaces/mlde_wsp_IAS_SAMMerge/RetryVLA; source env/activate.sh >/dev/null 2>&1
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=$1 MUJOCO_EGL_DEVICE_ID=$1 TMPDIR=/tmp
G=$1; K=$2; shift 2
W=${X_WORKERS:-7}
E8="--entries data/goal_rsi/audit_m0_s8/entries_s8.jsonl --audit_dir data/goal_rsi/audit_m0_s8 --tag e8"
echo "[x] start $K $* $(date -Is) gpu=$G host=$(hostname)"
case $K in
  x1)
    N=$1; B=$2; M=$3; EN=$4; O=runs/goal_rsi/x1/$N
    mkdir -p $O
    [ -f $O/eval_val/summary.json ] || python -m retryvla.eval.eval_goal --ckpt $B --mix "$M" --split val --workers $W \
      --out $O/eval_val || exit 1
    if [ "$EN" = 1 ]; then
      [ -f $O/eval_entries_e8/summary.json ] || python -m retryvla.eval.eval_goal_entries --ckpt $B --mix "$M" $E8 \
        --workers $W --out $O/eval_entries_e8 || exit 1
    fi ;;
  x2)
    S=$1; T=$2; P=$3; PC=$4; O=runs/goal_rsi/x2/s${S}_${T}_${P}
    [ -f $O/summary.json ] || python -m retryvla.eval.eval_goal_switch --orig runs/goal_rsi/orig_s$S/ckpt_02000 \
      --p_ckpt $PC --p_name $P --trigger $T --out $O --workers $W || exit 1 ;;
  e8)
    C=$1
    [ -f $C/eval_entries_e8/summary.json ] || python -m retryvla.eval.eval_goal_entries --ckpt $C $E8 --workers $W || exit 1 ;;
  *) echo "unknown kind $K"; exit 2 ;;
esac
echo "[x] JOB_DONE $K $* $(date -Is)"
