#!/bin/bash
# Extra real-time chase-camera flight on the demo replay: CHASE_UAV behind which, window T0..T1 (mission time).
#   REP=... CHASE_UAV=15 T0=395 T1=480 OUTD=/workspace/demo_b16k bash demo_chase_extra.sh
set -u
cd /workspace/sar/sim/airsim/px4 || exit 1
export LC_ALL=C.UTF-8 OMP_NUM_THREADS=4
SET=/workspace/px4_settings; tag=demo_chase_u${CHASE_UAV}
python3 make_settings.py --env landscape --replay $REP --clock-speed 1 --wind 4 2 0 \
   --pads-per-row 4 --auto-pads 0 --pad-matching 0 --out $SET/$tag.json || exit 1
python3 capture_frame.py add-camera $SET/$tag.json
N=$(python3 -c "import json;print(len(json.load(open('$SET/$tag.json'))['Vehicles']))")
bash run_stack.sh start landscape $N $SET/$tag.json > $OUTD/$tag.out 2>&1 || { echo STACK_FAILED; exit 1; }
rm -rf $OUTD/frames_$tag; mkdir -p $OUTD/frames_$tag
python3 -u px4_bridge.py $REP --settings $SET/$tag.json --env landscape --out $OUTD/$tag.jsonl --deconflict none >> $OUTD/$tag.out 2>&1 &
BR=$!
python3 capture_frame.py capture $SET/$tag.json $OUTD/$tag.jsonl $OUTD/frames_$tag --t $T0 --period 1 --until $T1 --chase $CHASE_UAV > $OUTD/${tag}_frames.log 2>&1
kill $BR 2>/dev/null; sleep 2
bash run_stack.sh stop >> $OUTD/$tag.out 2>&1
echo FLOWN $tag $(ls $OUTD/frames_$tag | grep -c png)
