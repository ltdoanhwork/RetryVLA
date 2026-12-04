#!/usr/bin/env bash
# Local watcher (agent box, CPU only) for the 2026-12-04 4-GPU shell: wait RUNNING -> envcheck GPUs 0-3 -> start the
# 4 GPU lanes (remote tmux rv_x4_g<k>) -> poll every 10 min (relaunch a vanished lane <= 3x, resumable) -> when all 4
# lanes print GPU_LANE_DONE: det shell kill (unless scripts/shells/keep_<id8>). Log: runs/_logs/rv_x4_watch.log
# usage: watch_4g.sh <shell id (full)>
R=/pfss/mlde/workspaces/mlde_wsp_IAS_SAMMerge/RetryVLA; ID=$1; S8=${ID:0:8}; cd /tmp; unset LD_LIBRARY_PATH
D="det"; log() { echo "[watch $(date -u +%FT%TZ)] $*"; }
LANES=("0 c3" "1 run lrsdbg_c1_s7 7 data/recovery/lrsdbg_c1_d0copy" "2 run lrsdbg_c2_s7 7 data/recovery/lrsdbg_c2_v2half"
       "3 run lrs2gt_s8 8 data/recovery/lrs_goal_v2gt_ds")
state() { $D shell list 2>/dev/null | tr -d '\r' | grep "$S8" | awk -F'|' '{print $4}' | tr -d ' '; }
until [ "$(state)" = RUNNING ]; do
  [ "$(state)" = TERMINATED ] && { log "shell terminated before RUNNING"; exit 1; }
  sleep 60; done
log "RUNNING"
if [ "$2" != monitor ]; then
sleep 30
for g in 0 1 2 3; do timeout 400 $D shell open $ID -- bash $R/scripts/shells/envcheck_gpu.sh $g </dev/null 2>&1 | tr -d '\r' | grep -E "GPU|OK|Error|FAIL"; done
fi
launch() {  # $1 = lane index
  set -- ${LANES[$1]}
  timeout 120 $D shell open $ID -- bash $R/scripts/shells/tmux_start.sh rv_x4_g$1 scripts/x1x2/gpu_lane.sh "$@" </dev/null 2>&1 | tr -d '\r' | grep -E "LAUNCHED|EXISTS|REFUSE"
}
[ "$2" = monitor ] || for k in 0 1 2 3; do launch $k; done
declare -A tries
while :; do
  sleep 600
  [ "$(state)" = RUNNING ] || { log "shell gone ($(state))"; exit 1; }
  sess=$(timeout 120 $D shell open $ID -- bash $R/scripts/shells/probe_tmux.sh </dev/null 2>/dev/null | tr -d '\r')
  log "$(echo "$sess" | grep -E 'TMUX|GPUS' | tr '\n' ' ')"
  echo "$sess" | grep -q "^TMUX" || { log "probe failed; skip this poll"; continue; }
  ndone=0
  for k in 0 1 2 3; do
    f=$(ls -t $R/runs/_logs/rv_x4_g${k}_*.log 2>/dev/null | head -1)
    if [ -n "$f" ] && grep -q GPU_LANE_DONE "$f"; then ndone=$((ndone + 1)); continue; fi
    if ! echo "$sess" | grep -q "rv_x4_g$k"; then
      t=${tries[$k]:-0}
      if [ $t -lt 3 ]; then
        # free X-queue locks this GPU held without DONE / FAILED (the job is resumable)
        for l in $R/runs/goal_rsi/x1x2_locks/*/; do
          [ -f $l/owner ] && grep -q "gpu=$k " $l/owner && [ ! -f $l/DONE ] && [ ! -f $l/FAILED ] && rm -rf "$l"; done
        log "lane $k vanished -> relaunch ($((t + 1)))"; tries[$k]=$((t + 1)); launch $k
      else log "lane $k vanished, no tries left"; ndone=$((ndone + 1)); fi
    fi
  done
  log "lanes done $ndone / 4"
  if [ $ndone -ge 4 ]; then
    [ -f $R/scripts/shells/keep_$S8 ] && { log "all done; keep file -> not killing"; exit 0; }
    log "all lanes done -> det shell kill $S8"; $D shell kill $ID; exit 0
  fi
done
