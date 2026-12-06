#!/bin/bash
# Live terminal view of one HIL window (for photographing the bench): flies UAV 15's survivor-response window on the
# Pixhawk 6C via the Jetson (same as run_window.sh; simulation-in-hardware, motors not driven) and prints the
# reference, the vehicle position and the error every 0.5 s. The log goes to photo.jsonl on the Jetson, not to runs/.
ssh -t orin@192.168.55.1 'cd ~/sar_ras_bench/hil && rm -f photo.jsonl && (./run_window.sh 15 390 450 photo.jsonl > photo_run.txt 2>&1 &)
sleep 1; clear
echo "HIL: Jetson Orin Nano Super -> Pixhawk 6C (PX4 1.15.1 SIH), UAV 15 survivor response"
echo "rebooting the Pixhawk and arming (about 40 s)..."
until [ -s photo.jsonl ]; do sleep 1; grep -q "refusing\|not confirmed\|not ready" photo_run.txt && { cat photo_run.txt; exit 1; }; done
printf "%8s %24s %24s %8s\n" "t (s)" "reference N,E,D (m)" "vehicle N,E,D (m)" "error"
tail -f --pid=$(pgrep -x run_window.sh) photo.jsonl | python3 -u -c "
import sys, json
for i, l in enumerate(sys.stdin):
    r = json.loads(l)
    if i % 5: continue
    f = lambda v: \"%7.1f %7.1f %7.1f\" % tuple(v)
    print(\"%8.1f %24s %24s %7.2f m\" % (r[\"t_mis\"], f(r[\"ref\"]), f(r[\"pos\"]), r[\"err\"]))
"
tail -1 photo_run.txt'
