#!/bin/bash
# R12 configuration B (docs/preregistrations/SITL_R12_PREREGISTRATION.md, Amendment A). On sar-ras-sim2.
set -u
cd /workspace/sar/sim/airsim/px4 || exit 1
export LC_ALL=C.UTF-8 OMP_NUM_THREADS=4
M=$1
R=/workspace/r12b_replays; OUT=/workspace/r12b_logs; export OUT
mkdir -p $R $OUT
COMMON="--agent oracle --initial-algo greedy --cf-algo greedy --ws-algo rcg --reach-m 360 --base-seed 6000 --no-network --sep-plan 26 --track-margin 0 --layer-fallback --require-verified-initial --pad-spacing 26"
export MKSET_ARGS='--pads-per-row 4 --auto-pads 0 --pad-matching 0 --pad-spacing 26'
declare -A WINDS=([20]='4 2 0' [21]='8 4 0' [22]='0 0 0')
declare -A GUSTS=([20]=2 [21]=3 [22]=2)
for m in 20 21 22; do
  rep=$R/r12b_m$m.json
  [ -f $rep ] || python3 make_replay.py e3-sitl --mission $m --env landscape --missions $M $COMMON \
      --out $rep > $R/r12b_m$m.log 2>&1 || { echo REPLAY_FAILED $m; tail -5 $R/r12b_m$m.log; }
  tail -1 $R/r12b_m$m.log | cut -c1-200
done
for m in 20 21 22; do
  tag=r12b_m$m; rep=$R/$tag.json
  [ -f $rep ] || continue
  [ -f $OUT/${tag}_eval.json ] && continue
  export WIND="${WINDS[$m]}"
  for try in 1 2; do
    bash run_replay.sh landscape $rep $tag 3 -- --deconflict none --gust-sigma ${GUSTS[$m]} --gust-tau 5 --gust-seed $m
    grep -q "eval exit 0" $OUT/$tag.out && break
    echo "retry $tag"
  done
done
echo R12B_DONE
