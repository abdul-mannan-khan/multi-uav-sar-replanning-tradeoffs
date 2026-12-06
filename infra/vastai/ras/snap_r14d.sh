#!/bin/bash
# Snapshot figure and supplementary video for the R14 configuration-D mission 30 (RCG): re-fly the same
# replay at ClockSpeed 1 with the overview camera, one frame every 10 s of simulated time, then build the
# composite frames (camera + recorded top-down map) and the video. Not an evidence flight.
set -u
cd /workspace/sar/sim/airsim/px4 || exit 1
export LC_ALL=C.UTF-8 OMP_NUM_THREADS=4
R=/workspace/r14d_replays; OUT=/workspace/r14d_snap; SET=/workspace/px4_settings
tag=r14d_snap_m30_rcg; rep=$R/r14d_m30_rcg.json
mkdir -p $OUT
export WIND='0 0 0'
python3 make_settings.py --env landscape --replay $rep --clock-speed 1 --wind 0 0 0 \
   --pads-per-row 4 --auto-pads 0 --pad-matching 0 --pad-spacing 24 --out $SET/$tag.json || exit 1
python3 capture_frame.py add-camera $SET/$tag.json
N=$(python3 -c "import json;print(len(json.load(open('$SET/$tag.json'))['Vehicles']))")
bash run_stack.sh start landscape $N $SET/$tag.json > $OUT/$tag.out 2>&1 || { echo STACK_FAILED; exit 1; }
rm -rf $OUT/frames; mkdir -p $OUT/frames
python3 -u px4_bridge.py $rep --settings $SET/$tag.json --env landscape --out $OUT/$tag.jsonl \
   --deconflict none --gust-sigma 2 --gust-tau 5 --gust-seed 30 >> $OUT/$tag.out 2>&1 &
BR=$!
python3 capture_frame.py capture $SET/$tag.json $OUT/$tag.jsonl $OUT/frames --t 0 --period 10 --until 1795 \
   > $OUT/frames.log 2>&1
wait $BR
bash run_stack.sh stop >> $OUT/$tag.out 2>&1
python3 make_video.py $OUT/frames $OUT/$tag.jsonl $rep $OUT/$tag.mp4 --fps 4 > $OUT/encode.log 2>&1
echo SNAP_DONE $(ls $OUT/frames | grep -c png)
