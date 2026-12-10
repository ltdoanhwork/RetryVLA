#!/usr/bin/env bash
# ARG G3 chain (NOTES 2026-12-10 04:40 UTC): bank generation (8 shards, 2 lanes) -> visual-check render -> WAIT for
# data/recovery/arg/VISUAL_OK (written by the agent after looking at the sheets) -> SFT (pi1 recipe) -> test RSR +
# nominal. Resumable: every stage has a DONE marker. Log: runs/_logs/arg_g3_chain.log
set -uo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO" && source env/activate.sh >/dev/null 2>&1
export PYTHONUNBUFFERED=1
LOG=runs/_logs/arg_g3_chain.log
M=data/recovery/arg
mkdir -p $M runs/_logs
say() { echo "$(date -u +%F' '%T) $*" | tee -a $LOG; }

lane() {  # lane <shards...>
  for s in "$@"; do
    [ -f $M/s$s/DONE ] && continue
    for try in 1 2 3; do
      say "gen shard $s try $try"
      python -m scripts.arg.gen_bank --shard $s --num_shards 8 --workers 8 >> runs/_logs/arg_gen_s$s.log 2>&1
      [ -f $M/s$s/DONE ] && break
    done
  done
}
lane 0 2 4 6 &
P1=$!
sleep 120
lane 1 3 5 7 &
P2=$!
wait $P1 $P2
n=$(ls $M/s*/DONE 2>/dev/null | wc -l)
say "bank shards done: $n / 8; episodes: $(cat $M/s*/DONE | awk '{s+=$1} END {print s}')"
[ "$n" -eq 8 ] || { say "ABORT: missing shards"; exit 1; }

if [ ! -f $M/VISUAL_RENDERED ]; then
  python .cursor/skills/retryvla-visual-check/scripts/render_traj.py --sample $M/s0/arg_obs --n 8 \
    --out runs/_analysis/visual_check/arg/arg_obs_s0 >> $LOG 2>&1 && touch $M/VISUAL_RENDERED
  say "visual check rendered -> runs/_analysis/visual_check/arg/arg_obs_s0 (waiting for $M/VISUAL_OK)"
fi
while [ ! -f $M/VISUAL_OK ]; do sleep 60; done
say "VISUAL_OK found"

SFT=$(ls -d runs/*_ARG_arg_sft_obs_rr 2>/dev/null | tail -1)
if [ -z "$SFT" ] || [ ! -d "$SFT/checkpoints/006000/pretrained_model" ]; then
  say "SFT start"
  python -m retryvla.train.sft configs/exp/arg_sft_obs.yaml >> runs/_logs/arg_sft.log 2>&1
  SFT=$(ls -d runs/*_ARG_arg_sft_obs_rr 2>/dev/null | tail -1)
fi
CK=$SFT/checkpoints/006000/pretrained_model
[ -d "$CK" ] || { say "ABORT: no checkpoint $CK"; exit 1; }
say "SFT done: $CK"

if ! ls -d runs/*_ARG_arg_sft_obs_rr_recover_test >/dev/null 2>&1 || [ ! -f "$(ls -d runs/*_ARG_arg_sft_obs_rr_recover_test | tail -1)/summary.json" ]; then
  python -m retryvla.eval.eval_recover configs/exp/m0_baseline_spatial.yaml milestone=ARG \
    recover_tag=arg_sft_obs_rr_recover_test policy.path=$CK "recover_eval.splits=[test]" eval.n_workers=12 \
    >> runs/_logs/arg_eval_recover.log 2>&1
fi
say "recover eval done"
if ! ls -d runs/*_ARG_arg_sft_obs_rr_nominal >/dev/null 2>&1 || [ ! -f "$(ls -d runs/*_ARG_arg_sft_obs_rr_nominal | tail -1)/summary.json" ]; then
  python -m retryvla.eval.eval_nominal configs/exp/m0_baseline_spatial.yaml milestone=ARG \
    nominal_tag=arg_sft_obs_rr_nominal policy.path=$CK eval.n_workers=12 eval.save_videos=none \
    >> runs/_logs/arg_eval_nominal.log 2>&1
fi
say "nominal eval done"
say "ALL DONE"
