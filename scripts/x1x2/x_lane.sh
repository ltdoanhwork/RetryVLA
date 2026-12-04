#!/usr/bin/env bash
# X1 / X2 shared queue lane: pulls the next unclaimed line of scripts/x1x2/queue.txt (claim = atomic mkdir under
# runs/goal_rsi/x1x2_locks/), runs scripts/x1x2/x_job.sh <gpu> <line>. Several lanes (GPUs) share one queue.
# A job that fails leaves its lock + a FAILED marker (not retried by this lane; rerun = delete the lock).
# usage: x_lane.sh <gpu>
R=/pfss/mlde/workspaces/mlde_wsp_IAS_SAMMerge/RetryVLA; cd $R
G=$1; L=runs/goal_rsi/x1x2_locks; mkdir -p $L
# 2026-12-04: the LIBERO-Goal hdf5 (init states) were wiped from the HF cache; wait until all 10 are re-fetched
HD=/pfss/mlde/workspaces/mlde_wsp_IAS_SAMMerge/.cache/huggingface/hub/datasets--yifengzhu-hf--LIBERO-datasets/snapshots/f13aa24a3da8c43c7225569f28c562979fa0e35a/libero_goal
until [ $(ls $HD/*_demo.hdf5 2>/dev/null | wc -l) -ge 10 ]; do echo "[lane $G] waiting for LIBERO-Goal hdf5 ($(ls $HD/*_demo.hdf5 2>/dev/null | wc -l)/10) $(date -Is)"; sleep 300; done
while :; do
  got=""
  while IFS= read -r line; do
    [ -z "$line" ] && continue; [[ "$line" == \#* ]] && continue
    id=$(echo "$line" | md5sum | cut -c1-12)
    if mkdir $L/$id 2>/dev/null; then echo "$line" > $L/$id/job; echo "gpu=$G host=$(hostname) $(date -Is)" > $L/$id/owner; got="$line"; break; fi
  done < scripts/x1x2/queue.txt
  [ -z "$got" ] && break
  echo "[lane $G] >>> $got"
  if bash scripts/x1x2/x_job.sh $G $got; then touch $L/$id/DONE; nf=0
  else touch $L/$id/FAILED; nf=$((${nf:-0} + 1)); echo "[lane $G] FAILED $got"
    [ $nf -ge 2 ] && { echo "[lane $G] 2 consecutive failures -> stop lane (fix, delete FAILED locks, relaunch)"; break; }
  fi
done
echo "[lane $G] X_LANE_DONE $(date -Is)"
