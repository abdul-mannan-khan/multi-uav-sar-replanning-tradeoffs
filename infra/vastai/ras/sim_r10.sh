#!/bin/bash
# R10 paired SITL campaign (docs/preregistrations/SITL_R10_PREREGISTRATION.md). On sar-ras-sim.
set -u
cd /workspace/sar/sim/airsim/px4 || exit 1
export LC_ALL=C.UTF-8 OMP_NUM_THREADS=4
M=$1
R=/workspace/r10_replays; OUT=/workspace/r10_logs; export OUT
mkdir -p $R $OUT
COMMON="--agent oracle --ws-algo de --cf-algo de --initial-algo de --initial-mode cf --base-seed 6000 --no-network --ws-rho 1.0 --ws-sigma 0.01"
export MKSET_ARGS='--pads-per-row 4 --auto-pads 0 --pad-matching 0'
declare -A WINDS=([10]='0 0 0' [11]='4 2 0' [12]='8 4 0' [13]='4 2 0')
for m in 10 11 12; do for arm in ws wsr; do
  rep=$R/r10_m${m}_$arm.json
  [ -f $rep ] || python3 make_replay.py e3-sitl --mission $m --env landscape --missions $M $COMMON \
      $([ $arm = wsr ] && echo --ws-repair) --out $rep > $R/r10_m${m}_$arm.log 2>&1 || { echo REPLAY_FAILED $m $arm; tail -5 $R/r10_m${m}_$arm.log; }
done; done
rep=$R/r10_m13_wsr.json
[ -f $rep ] || python3 make_replay.py e3-sitl --mission 13 --env landscape --missions $M $COMMON --ws-repair --out $rep > $R/r10_m13_wsr.log 2>&1 || echo REPLAY_FAILED 13
for m in 10 11 12 13; do for arm in ws wsr; do
  tag=r10_m${m}_$arm; rep=$R/$tag.json
  [ -f $rep ] || continue
  [ -f $OUT/${tag}_eval.json ] && continue
  export WIND="${WINDS[$m]}"
  for try in 1 2; do
    bash run_replay.sh landscape $rep $tag 3 -- --deconflict none
    grep -q "eval exit 0" $OUT/$tag.out && break
    echo "retry $tag"
  done
done; done
echo R10_DONE
