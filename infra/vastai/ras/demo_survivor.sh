#!/bin/bash
# IEEE Access demo: the new-survivor case. Re-fly an R16b mission whose survivor report at 400 s triggered an accepted
# replan (MISSION, default 63, arm WS-R) at ClockSpeed 1: overview frames every 2 s from 380 s until the response has
# settled (END, default 760 s), then a chase flight behind the UAV that moves farthest toward the reported cluster.
set -u
cd /workspace/sar/sim/airsim/px4 || exit 1
export LC_ALL=C.UTF-8 OMP_NUM_THREADS=4
M=${MISSION:-63}; END=${END:-760}
REP=/workspace/r16b_replays/r16b_m${M}_wsr.json; OUT=/workspace/demo_surv; SET=/workspace/px4_settings
mkdir -p $OUT
python3 - <<PY > $OUT/info.txt
import json, numpy as np
r = json.load(open('$REP'))
ev = [e for e in r['events'] if round(e['t']) == 400][0]
print('verdict', (ev.get('verdict') or {}).get('accepted'))
last, best = {}, (0, None)
for d in sorted(r['dispatches'], key=lambda x: x['t']):
    g = np.array(d['goal'][:2], float)
    if d['uav'] in last and 400 <= d['t'] < 650:
        m = float(np.linalg.norm(g - last[d['uav']]))
        if m > best[0]: best = (m, d['uav'])
    last[d['uav']] = g
print('chase', best[1], round(best[0]))
PY
cat $OUT/info.txt
CH=$(awk '/^chase/{print $2}' $OUT/info.txt)
case $((M % 3)) in 0) W='0 0 0';; 1) W='4 2 0';; 2) W='8 4 0';; esac
fly() {
  tag=$1; shift
  python3 make_settings.py --env landscape --replay $REP --clock-speed 1 --wind $W \
     --pads-per-row 4 --auto-pads 0 --pad-matching 0 --out $SET/$tag.json || return 1
  python3 capture_frame.py add-camera $SET/$tag.json
  N=$(python3 -c "import json;print(len(json.load(open('$SET/$tag.json'))['Vehicles']))")
  bash run_stack.sh start landscape $N $SET/$tag.json > $OUT/$tag.out 2>&1 || { echo STACK_FAILED $tag; return 1; }
  rm -rf $OUT/frames_$tag; mkdir -p $OUT/frames_$tag
  python3 -u px4_bridge.py $REP --settings $SET/$tag.json --env landscape --out $OUT/$tag.jsonl --deconflict none >> $OUT/$tag.out 2>&1 &
  BR=$!
  python3 capture_frame.py capture $SET/$tag.json $OUT/$tag.jsonl $OUT/frames_$tag "$@" > $OUT/${tag}_frames.log 2>&1
  kill $BR 2>/dev/null; sleep 2
  bash run_stack.sh stop >> $OUT/$tag.out 2>&1
  echo FLOWN $tag $(ls $OUT/frames_$tag | grep -c png)
}
fly surv_overview --t 380 --period 2 --until $END
fly surv_chase --t 395 --period 1 --until $END --chase $CH
echo SURV_DONE
