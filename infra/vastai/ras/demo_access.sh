#!/bin/bash
# IEEE Access demo (not evidence): re-fly the R10 mission-13 replay (16 UAVs, CFDE initial deployment,
# WS-R replans; the same plan as the evidence flight) at ClockSpeed 1 with the R10 wind (4 2 0 m/s).
#   Flight 1: overview camera following the fleet, one frame every 5 s of mission time, whole mission.
#   Flight 2: chase camera behind UAV 14 at 1 frame/s from 880 to 1080 s (the NFZ replan at 900 s moves it 115 m).
set -u
cd /workspace/sar/sim/airsim/px4 || exit 1
export LC_ALL=C.UTF-8 OMP_NUM_THREADS=4
REP=${REP:-/workspace/demo/r10_m13_wsr.json}; OUT=${DEMO_OUT:-/workspace/demo}; SET=/workspace/px4_settings
mkdir -p $OUT $SET
fly() {  # tag capture-args...
  tag=$1; shift
  python3 make_settings.py --env landscape --replay $REP --clock-speed 1 --wind 4 2 0 \
     --pads-per-row 4 --auto-pads 0 --pad-matching 0 --out $SET/$tag.json || return 1
  python3 capture_frame.py add-camera $SET/$tag.json
  N=$(python3 -c "import json;print(len(json.load(open('$SET/$tag.json'))['Vehicles']))")
  bash run_stack.sh start landscape $N $SET/$tag.json > $OUT/$tag.out 2>&1 || { echo STACK_FAILED $tag; return 1; }
  rm -rf $OUT/frames_$tag; mkdir -p $OUT/frames_$tag
  python3 -u px4_bridge.py $REP --settings $SET/$tag.json --env landscape --out $OUT/$tag.jsonl \
     --deconflict none >> $OUT/$tag.out 2>&1 &
  BR=$!
  python3 capture_frame.py capture $SET/$tag.json $OUT/$tag.jsonl $OUT/frames_$tag "$@" > $OUT/${tag}_frames.log 2>&1
  if [ "$tag" = demo_overview ]; then wait $BR; else kill $BR 2>/dev/null; sleep 2; fi
  bash run_stack.sh stop >> $OUT/$tag.out 2>&1
  echo FLOWN $tag $(ls $OUT/frames_$tag | grep -c png)
}
fly demo_overview --t 0 --period 5 --until 1795
fly demo_chase --t 880 --period 1 --until 1080 --chase 14
python3 make_video.py $OUT/frames_demo_chase $OUT/demo_chase.jsonl $REP $OUT/demo_chase.mp4 --fps 10 > $OUT/chase_encode.log 2>&1
echo DEMO_DONE
