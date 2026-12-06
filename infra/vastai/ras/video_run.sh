#!/bin/bash
# Supplementary video: re-fly LandscapeMountains mission 0 (same replay as the evidence flight) at
# ClockSpeed 1 with a chase camera behind UAV $CHASE, capturing one frame per simulated second from
# $T0 to $T1; the flight is stopped after the capture window. Then encode the composite video.
set -u
cd /workspace/sar/sim/airsim/px4 || exit 1
export LC_ALL=C.UTF-8 OMP_NUM_THREADS=4
R=/workspace/ras_replays; OUT=/workspace/ras_logs; SET=/workspace/px4_settings
CHASE=${CHASE:-7}; T0=${T0:-780}; T1=${T1:-1420}
tag=ras_video_landscape_m0
python3 make_settings.py --env landscape --replay $R/ras_landscape_m0.json --clock-speed 1 --wind 4 2 0 \
   --pads-per-row 4 --auto-pads 0 --pad-matching 0 --out $SET/$tag.json || exit 1
python3 capture_frame.py add-camera $SET/$tag.json
N=$(python3 -c "import json;print(len(json.load(open('$SET/$tag.json'))['Vehicles']))")
bash run_stack.sh start landscape $N $SET/$tag.json > $OUT/$tag.out 2>&1 || { echo STACK_FAILED; exit 1; }
rm -rf $OUT/frames_$tag; mkdir -p $OUT/frames_$tag
python3 -u px4_bridge.py $R/ras_landscape_m0.json --settings $SET/$tag.json --env landscape \
   --out $OUT/$tag.jsonl --deconflict none >> $OUT/$tag.out 2>&1 &
BR=$!
python3 capture_frame.py capture $SET/$tag.json $OUT/$tag.jsonl $OUT/frames_$tag \
   --t $T0 --period 1 --until $T1 --chase $CHASE > $OUT/${tag}_frames.log 2>&1
kill $BR 2>/dev/null; sleep 2
bash run_stack.sh stop >> $OUT/$tag.out 2>&1
python3 make_video.py $OUT/frames_$tag $OUT/$tag.jsonl $R/ras_landscape_m0.json $OUT/${tag}.mp4 --fps 10 \
   > $OUT/${tag}_encode.log 2>&1
echo VIDEO_DONE $(ls $OUT/frames_$tag | grep -c png)
