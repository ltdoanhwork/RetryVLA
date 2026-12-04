#!/usr/bin/env bash
# Local watcher (agent box, CPU only, 2026-12-04) for RetryVLA GPU lanes on ONE shell.
# usage: watch_lanes.sh <shell id> <lanes file> <own|borrow>
#   lanes file: one line per lane "<gpu> <gpu_lane.sh mode> [args...]"; session = rv_x4_g<gpu>.
# Every 10 min: probe_owner.sh on the shell.
# - lane log has GPU_LANE_DONE -> done; session missing without it -> relaunch (resumable; <= 3x), after freeing the
#   X-queue locks that lane held without DONE / FAILED.
# - borrow mode: owner activity = a non-rv_ tmux session that was not there at start, or a non-ours process >= 50 %
#   CPU. 2 consecutive active polls -> back-off: kill ONLY our rv_x4_* sessions (kill_rv.sh), free their locks; wait
#   for 2 clear polls, relaunch.
# - all lanes done -> own mode: det shell kill (unless scripts/shells/keep_<id8>); borrow mode: just exit.
R=/pfss/mlde/workspaces/mlde_wsp_IAS_SAMMerge/RetryVLA; ID=$1; LF=$2; MODE=$3; S8=${ID:0:8}; cd /tmp; unset LD_LIBRARY_PATH
D="det"; log() { echo "[watch $(date -u +%FT%TZ)] $*"; }
mapfile -t LANES < <(grep -v '^#' $R/$LF | grep -v '^$')
probe() { timeout 150 $D shell open $ID -- bash $R/scripts/shells/probe_owner.sh </dev/null 2>/dev/null | tr -d '\r'; }
launch() { local g=${1%% *}; timeout 120 $D shell open $ID -- bash $R/scripts/shells/tmux_start.sh rv_x4_g$g scripts/x1x2/gpu_lane.sh $1 </dev/null 2>&1 | tr -d '\r' | grep -E "LAUNCHED|EXISTS|REFUSE"; }
freelocks() { for l in $R/runs/goal_rsi/x1x2_locks/*/; do [ -f $l/owner ] && grep -q "gpu=$1 host=$2 " $l/owner && [ ! -f $l/DONE ] && [ ! -f $l/FAILED ] && { log "free lock $(cat $l/job)"; rm -rf "$l"; }; done; }
p=$(probe); BASE_TMUX=$(echo "$p" | grep '^TMUX' | cut -d' ' -f2- | tr ' ' '\n' | grep -v '^rv_' | grep -v '^$' | sort | tr '\n' ' ')
HOSTC=$(timeout 90 $D shell open $ID -- bash $R/scripts/shells/probe.sh </dev/null 2>/dev/null | tr -d '\r' | awk '$1=="HOST"{print $2}' | tail -1)
log "start mode=$MODE host=$HOSTC lanes=${#LANES[@]} owner_tmux_at_start='$BASE_TMUX'"
declare -A tries; act=0; clear=0; backed=0
while :; do
  sleep 600
  st=$($D shell list 2>/dev/null | tr -d '\r' | grep "$S8" | awk -F'|' '{print $4}' | tr -d ' ')
  [ "$st" = RUNNING ] || { log "shell not RUNNING ($st) -> exit"; exit 1; }
  p=$(probe); echo "$p" | grep -q '^TMUX' || { log "probe failed; skip"; continue; }
  sess=$(echo "$p" | grep '^TMUX')
  log "$(echo "$p" | grep -E '^(GPU|CPU|TMUX)' | tr '\n' ' ')"
  if [ "$MODE" = borrow ]; then
    newt=$(echo "$sess" | cut -d' ' -f2- | tr ' ' '\n' | grep -v '^rv_' | grep -v '^$' | sort | tr '\n' ' ')
    oproc=$(echo "$p" | awk '$1=="PROC" && $4==0 && $3+0>=50' | head -3 | tr '\n' ';')
    if [ "$newt" != "$BASE_TMUX" ] || [ -n "$oproc" ]; then act=$((act + 1)); clear=0; log "owner activity ($act): tmux='$newt' procs='$oproc'"
    else act=0; clear=$((clear + 1)); fi
    if [ $backed = 0 ] && [ $act -ge 2 ]; then
      log "BACK-OFF: killing our rv_x4_* sessions"
      timeout 200 $D shell open $ID -- bash $R/scripts/shells/kill_rv.sh $(for l in "${LANES[@]}"; do echo rv_x4_g${l%% *}; done) </dev/null 2>&1 | tr -d '\r' | grep -E "KILLED|NOSESSION"
      for l in "${LANES[@]}"; do freelocks ${l%% *} $HOSTC; done; backed=1; continue
    fi
    if [ $backed = 1 ]; then
      [ $clear -ge 2 ] || continue
      log "owner quiet for 2 polls -> relaunch"; backed=0; BASE_TMUX=$newt
    fi
  fi
  ndone=0
  for l in "${LANES[@]}"; do
    g=${l%% *}
    f=$(ls -t $R/runs/_logs/rv_x4_g${g}_*.log 2>/dev/null | head -1)
    if [ -n "$f" ] && grep -q GPU_LANE_DONE "$f"; then ndone=$((ndone + 1)); continue; fi
    if ! echo "$sess" | grep -qw "rv_x4_g$g"; then
      t=${tries[$g]:-0}
      if [ $t -lt 3 ]; then freelocks $g $HOSTC; log "lane $g missing -> relaunch ($((t + 1)))"; tries[$g]=$((t + 1)); launch "$l"
      else log "lane $g missing, no tries left"; ndone=$((ndone + 1)); fi
    fi
  done
  log "lanes done $ndone / ${#LANES[@]}"
  if [ $ndone -ge ${#LANES[@]} ]; then
    if [ "$MODE" = own ] && [ ! -f $R/scripts/shells/keep_$S8 ]; then log "all done -> det shell kill $S8"; $D shell kill $ID; fi
    log "ALL_LANES_DONE"; exit 0
  fi
done
