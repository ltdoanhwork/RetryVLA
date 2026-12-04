#!/usr/bin/env bash
# One GPU lane (2026-12-04): first the LRS-G debug items (DEBUG_2026-11-27_LRS section 3), then the shared X1 / X2
# queue (scripts/x1x2/x_lane.sh). Resumable (every step skips finished outputs).
# usage: gpu_lane.sh <gpu> c3   ["name,seed,root" ...]  (M0 predictions -> C3 dataset -> lrsdbg_c3_s7 -> listed runs)
#        gpu_lane.sh <gpu> runs "name,seed,root" ...    (dbg_run.sh control / seed runs in order)
#        gpu_lane.sh <gpu> none                         (X queue only)
R=/pfss/mlde/workspaces/mlde_wsp_IAS_SAMMerge/RetryVLA; cd $R
G=$1; M=$2; shift 2
echo "[gpu_lane $G] start $M $* $(date -Is) host=$(hostname)"
case $M in
  c3) bash scripts/lrs/dbg_laneA.sh $G "$@" ;;
  runs) bash scripts/lrs/dbg_laneB.sh $G "$@" ;;
  none) ;;
esac
echo "[gpu_lane $G] LRS_PART_DONE rc=$? $(date -Is)"
bash scripts/x1x2/x_lane.sh $G
echo "[gpu_lane $G] GPU_LANE_DONE $(date -Is)"
