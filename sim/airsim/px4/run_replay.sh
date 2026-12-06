#!/bin/bash
# End-to-end replay on the simulation host: settings -> AirSim + N PX4 -> bridge
# -> evaluation -> stop.
#
# Usage: [WIND='4 2 0'] [MKSET_ARGS='--pads-per-row 4 ...'] run_replay.sh ENV REPLAY.json TAG [CLOCK_SPEED] [-- extra px4_bridge.py args]
#   ENV = landscape | nh
# Outputs in $OUT (default /workspace/px4_logs): TAG.jsonl (log), TAG.out (console),
# TAG_eval.json (evaluation), TAG_cov.png, settings in /workspace/px4_settings/TAG.json
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
ENV=$1; REPLAY=$2; TAG=$3; CS=${4:-1}
shift 3; [ $# -gt 0 ] && shift
[ "${1:-}" = "--" ] && shift
OUT=${OUT:-/workspace/px4_logs}
SET=/workspace/px4_settings
mkdir -p $OUT $SET
cd "$HERE"
python3 make_settings.py --env $ENV --replay $REPLAY --clock-speed $CS ${WIND:+--wind $WIND} ${MKSET_ARGS:-} \
    --out $SET/$TAG.json || exit 1
N=$(python3 -c "import json;print(len(json.load(open('$SET/$TAG.json'))['Vehicles']))")
echo "== $TAG: $ENV, $N vehicles, ClockSpeed $CS" | tee $OUT/$TAG.out
bash run_stack.sh start $ENV $N $SET/$TAG.json >> $OUT/$TAG.out 2>&1 || { echo STACK_FAILED | tee -a $OUT/$TAG.out; exit 1; }
python3 -u px4_bridge.py $REPLAY --settings $SET/$TAG.json --env $ENV --out $OUT/$TAG.jsonl "$@" \
    >> $OUT/$TAG.out 2>&1
echo "bridge exit $?" >> $OUT/$TAG.out
python3 evaluate_replay.py $OUT/$TAG.jsonl --replay $REPLAY --out $OUT/${TAG}_eval.json \
    --plot $OUT/${TAG}_cov.png > $OUT/${TAG}_eval.txt 2>&1
echo "eval exit $?" >> $OUT/$TAG.out
cp /workspace/px4_run/airsim.log $OUT/${TAG}_airsim.log 2>/dev/null
for d in /workspace/px4_run/px4_*; do cp $d/out.log $OUT/${TAG}_$(basename $d).log 2>/dev/null; done
bash run_stack.sh stop >> $OUT/$TAG.out 2>&1
echo RUN_DONE >> $OUT/$TAG.out
