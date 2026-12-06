#!/bin/bash
# sar-ras-sim: R6 campaign. Replays (DE planner, oracle updates) for 3 missions x 2
# environments, flown on 8 PX4 SITL autopilots in AirSim at ClockSpeed 3 with a
# steady 4.5 m/s wind; then the frame sequence for the video (mission 0, Landscape,
# ClockSpeed 1, first --video-s s) and the summary.
#
#   sh infra/vastai/ras/sim_chain.sh MISSIONS.jsonl [replays|fly|video|summary|all]
set -u
cd /workspace/sar/sim/airsim/px4 || exit 1
export LC_ALL=C.UTF-8 OMP_NUM_THREADS=4
M=$1; STEP=${2:-all}
R=/workspace/ras_replays; OUT=/workspace/ras_logs; export OUT
mkdir -p $R $OUT
PLANNER="--ws-algo de --cf-algo de --initial-algo de --initial-mode cf --base-seed 6000 --agent oracle --ws-repair --no-network"
export WIND='4 2 0'
export MKSET_ARGS='--pads-per-row 4 --auto-pads 0 --pad-matching 0'

if [ "$STEP" = replays ] || [ "$STEP" = all ]; then
  for env in landscape nh; do for m in 0 1 2; do
    python3 make_replay.py e3-sitl --mission $m --env $env --missions $M $PLANNER \
      --out $R/ras_${env}_m$m.json > $R/ras_${env}_m$m.log 2>&1 || { echo REPLAY_FAILED $env $m; exit 1; }
    tail -1 $R/ras_${env}_m$m.log
  done; done
fi
if [ "$STEP" = fly ] || [ "$STEP" = all ]; then
  for env in landscape nh; do for m in 0 1 2; do
    tag=ras_${env}_m$m
    [ -f $OUT/${tag}_eval.json ] && { echo "skip $tag (done)"; continue; }
    for try in 1 2; do
      bash run_replay.sh $env $R/$tag.json $tag 3 -- --deconflict none
      grep -q "eval exit 0" $OUT/$tag.out && break
      echo "retry $tag"
    done
    grep -h "J exec\|coverage_ratio" $OUT/${tag}_eval.txt 2>/dev/null | head -2
  done; done
fi
if [ "$STEP" = video ] || [ "$STEP" = all ]; then
  # Video flight: Landscape mission 0 at ClockSpeed 1 with the external camera; frames every 2 s.
  tag=ras_video_landscape_m0
  python3 make_settings.py --env landscape --replay $R/ras_landscape_m0.json --clock-speed 1 --wind $WIND \
     $MKSET_ARGS --out /workspace/px4_settings/$tag.json || exit 1
  python3 capture_frame.py add-camera /workspace/px4_settings/$tag.json
  N=$(python3 -c "import json;print(len(json.load(open('/workspace/px4_settings/$tag.json'))['Vehicles']))")
  bash run_stack.sh start landscape $N /workspace/px4_settings/$tag.json > $OUT/$tag.out 2>&1 || exit 1
  mkdir -p $OUT/frames_$tag
  python3 capture_frame.py capture /workspace/px4_settings/$tag.json $OUT/$tag.jsonl $OUT/frames_$tag \
     --t 0 --period 1 --until ${VIDEO_S:-1800} > $OUT/${tag}_frames.log 2>&1 &
  CAP=$!
  python3 -u px4_bridge.py $R/ras_landscape_m0.json --settings /workspace/px4_settings/$tag.json --env landscape \
     --out $OUT/$tag.jsonl --deconflict none >> $OUT/$tag.out 2>&1
  kill $CAP 2>/dev/null
  bash run_stack.sh stop >> $OUT/$tag.out 2>&1
  python3 evaluate_replay.py $OUT/$tag.jsonl --replay $R/ras_landscape_m0.json --out $OUT/${tag}_eval.json \
     --plot $OUT/${tag}_cov.png > $OUT/${tag}_eval.txt 2>&1
fi
if [ "$STEP" = summary ] || [ "$STEP" = all ]; then
  python3 write_ras_summary.py $OUT/sitl_summary.json --replays $R --evals $OUT/ras_landscape_m*_eval.json $OUT/ras_nh_m*_eval.json \
     --wind "$WIND" --note "RAS R6: DE planner (CF initial 2500, WS-R 600 / CF 2500 re-plans, no radio model), oracle updates, verifier; PX4 v1.14.3 lockstep, AirSim 1.8.1, 8 UAVs, 1800 s, ClockSpeed 3, wind NED (4,2,0)"
fi
echo SIM_CHAIN_DONE
