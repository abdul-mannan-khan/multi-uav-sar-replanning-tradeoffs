#!/bin/bash
# R20 laptop side: one AirSim launch (under resman) and one hardware-in-the-loop flight per method.
#   bash sim/hil/r20_campaign.sh METHOD [METHOD ...]      (run from the repository root)
J=orin@192.168.55.1
TAG=${TAG:-}            # TAG=b: second mission state (plans outB, runs in runs_b, results in flights_b)
[ -n "$TAG" ] && ENVJ="PLANS=outB RUNS=runs_b" || ENVJ=""; RUNS=runs${TAG:+_$TAG}; FL=flights${TAG:+_$TAG}
for M in "$@"; do
  for attempt in 1 2 3; do
    O=results/ras/r20_hil/air${TAG:+_$TAG}_${M}_a$attempt; mkdir -p $O
    resman run -m 5G -g 3G -n airsim-hitl-50972 -- bash sim/hil/r20_airsim.sh $O > $O/resman.txt 2>&1 &
    RP=$!
    for i in $(seq 1 500); do ss -ltn | grep -q ':4560' && break; sleep 3; done
    ss -ltn | grep -q ':4560' || { echo "$(date +%T) $M attempt $attempt: AirSim did not start"; kill $RP 2>/dev/null; touch $O/STOP; sleep 15; continue; }
    sleep 5
    echo "$(date +%T) $M attempt $attempt: AirSim up, flying"
    ssh -o BatchMode=yes -o ServerAliveInterval=30 $J "cd ~/sar50972_hil && { [ -d $RUNS/$M ] && mv $RUNS/$M $RUNS/${M}_failed_$(date +%H%M%S); true; } && $ENVJ bash bench.sh fly '$M'"
    rc=$?
    touch $O/STOP; wait
    mkdir -p results/ras/r20_hil/$FL
    rsync -a $J:~/sar50972_hil/$RUNS/ results/ras/r20_hil/$FL/
    echo "$(date +%T) $M attempt $attempt: exit $rc; $(tail -1 results/ras/r20_hil/$FL/$M/run.log 2>/dev/null)"
    [ $rc -eq 0 ] && grep -q FLIGHT_DONE results/ras/r20_hil/$FL/$M/run.log && break
    sleep 10
  done
done
echo "$(date +%T) CAMPAIGN_DONE $*"
