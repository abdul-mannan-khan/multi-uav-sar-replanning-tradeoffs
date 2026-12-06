#!/bin/bash
# R16b: R16 re-flown with --immediate-exit (docs/preregistrations/ACCESS_R15_R16_PREREGISTRATION.md, section R16b).
#   bash infra/vastai/ras/sim_r16.sh MISSIONS.jsonl "60 61 62"
set -u
cd /workspace/sar/sim/airsim/px4 || exit 1
export LC_ALL=C.UTF-8 OMP_NUM_THREADS=4
M=$1; MS=$2
R=/workspace/r16b_replays; OUT=/workspace/r16b_logs; export OUT
mkdir -p $R $OUT
COMMON="--agent oracle --ws-algo de --cf-algo de --initial-algo de --initial-mode cf --base-seed 6000 --no-network --ws-rho 1.0 --ws-sigma 0.01 --immediate-exit"
export MKSET_ARGS='--pads-per-row 4 --auto-pads 0 --pad-matching 0'
for m in $MS; do for arm in ws wsr; do
  rep=$R/r16b_m${m}_$arm.json
  [ -f $rep ] || python3 make_replay.py e3-sitl --mission $m --env landscape --missions $M $COMMON \
      $([ $arm = wsr ] && echo --ws-repair) --out $rep > $R/r16b_m${m}_$arm.log 2>&1 || { echo REPLAY_FAILED $m $arm; tail -5 $R/r16b_m${m}_$arm.log; }
done; done
for m in $MS; do for arm in ws wsr; do
  tag=r16b_m${m}_$arm; rep=$R/$tag.json
  [ -f $rep ] || continue
  [ -f $OUT/${tag}_eval.json ] && continue
  case $((m % 3)) in 0) export WIND='0 0 0';; 1) export WIND='4 2 0';; 2) export WIND='8 4 0';; esac
  for try in 1 2; do
    bash run_replay.sh landscape $rep $tag 3 -- --deconflict none
    grep -q "eval exit 0" $OUT/$tag.out && break
    echo "retry $tag"
  done
done; done
echo R16B_DONE
