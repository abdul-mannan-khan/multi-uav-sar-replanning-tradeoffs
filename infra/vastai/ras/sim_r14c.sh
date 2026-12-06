#!/bin/bash
# R14 configuration C (Amendment B: fault keep-out) paired SITL campaign (docs/preregistrations/SITL_R14_PREREGISTRATION.md).
#   bash infra/vastai/ras/sim_r14.sh MISSIONS.jsonl "m:arm:clock m:arm:clock ..."
set -u
cd /workspace/sar/sim/airsim/px4 || exit 1
export LC_ALL=C.UTF-8 OMP_NUM_THREADS=4
M=$1; JOBS=$2
R=${R14_REPLAYS:-/workspace/r14_replays}; OUT=${R14_LOGS:-/workspace/r14_logs}; export OUT
TAGP=${TAGP:-r14}
mkdir -p $R $OUT
BASE="--agent oracle --initial-algo greedyls --base-seed 6000 --no-network --sep-plan 24 --track-margin 0 --layer-fallback --require-verified-initial --pad-spacing 24 ${EXTRA_PLAN:-}"
export MKSET_ARGS='--pads-per-row 4 --auto-pads 0 --pad-matching 0 --pad-spacing 24'
for job in $JOBS; do
  IFS=: read m arm cs <<< "$job"
  if [ $arm = rcg ]; then PL="--ws-algo rcg --cf-algo rcg --reach-m 360"; else PL="--ws-algo greedyls --cf-algo greedyls"; fi
  rep=$R/${TAGP}_m${m}_$arm.json
  [ -f $rep ] || python3 make_replay.py e3-sitl --mission $m --env landscape --missions $M $BASE $PL \
      --out $rep > $R/${TAGP}_m${m}_$arm.log 2>&1 || { echo REPLAY_FAILED $m $arm; tail -3 $R/${TAGP}_m${m}_$arm.log; continue; }
done
for job in $JOBS; do
  IFS=: read m arm cs <<< "$job"
  tag=${TAGP}_m${m}_${arm}_cs$cs; rep=$R/${TAGP}_m${m}_$arm.json
  [ -f $rep ] || continue
  [ -f $OUT/${tag}_eval.json ] && continue
  case $((m % 3)) in 0) export WIND='0 0 0';; 1) export WIND='4 2 0';; 2) export WIND='8 4 0';; esac
  g=$([ $((m % 2)) = 0 ] && echo 2 || echo 3)
  for try in 1 2; do
    bash run_replay.sh landscape $rep $tag $cs -- --deconflict none --gust-sigma $g --gust-tau 5 --gust-seed $m
    grep -q "eval exit 0" $OUT/$tag.out && break
    echo "retry $tag"
  done
  PYTHONPATH=/workspace/sar:. python3 r12_extra.py $OUT/$tag.jsonl --replay $rep --margin 14 --out $OUT/${tag}_extra.json > /dev/null 2>&1
done
echo ${TAGP}_DONE
