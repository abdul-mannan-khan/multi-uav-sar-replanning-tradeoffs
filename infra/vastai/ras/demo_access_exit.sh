#!/bin/bash
# IEEE Access demo re-fly with the demonstration options: immediate exit, footprint keep-out, survivor priority 3.
# (16 UAVs, CFDE initial, DE WS-R replans, --immediate-exit), then the overview + chase capture of demo_access.sh.
set -u
cd /workspace/sar/sim/airsim/px4 || exit 1
export LC_ALL=C.UTF-8 OMP_NUM_THREADS=4
D=${DEMO_DIR:-/workspace/demo_exit}; mkdir -p $D
COMMON="--agent oracle --ws-algo de --cf-algo de --initial-algo de --initial-mode cf --base-seed 6000 --no-network --ws-rho 1.0 --ws-sigma 0.01 --immediate-exit --footprint-keepout --survivor-priority ${SURV_PRIORITY:-3} --initial-budget ${INIT_BUDGET:-2500}"
python3 make_replay.py e3-sitl --mission 13 --env landscape --missions /workspace/sar/results/ras/r10_missions_20260928_232614.jsonl \
   $COMMON --ws-repair --out $D/r10_m13_wsr.json > $D/replay.log 2>&1 || { echo REPLAY_FAILED; tail -5 $D/replay.log; exit 1; }
cd /workspace/sar && REP=$D/r10_m13_wsr.json DEMO_OUT=$D bash infra/vastai/ras/demo_access.sh
