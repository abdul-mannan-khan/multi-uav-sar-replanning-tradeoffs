#!/bin/bash
# R20: replay every leg of every plan on the Pixhawk (one reboot and one flight per leg); run on the Jetson in
# ~/sar_ras_bench/r20. Resumable: a leg with a .ok marker is skipped. Up to 3 attempts per leg.
cd ~/sar_ras_bench/r20
export PYTHONPATH=~/sar_ras_bench/pylib
mkdir -p logs
reboot_board() {
  timeout 40 python3 -c "
from pymavlink import mavutil
m=mavutil.mavlink_connection('/dev/ttyACM0', baud=921600); hb=m.wait_heartbeat(timeout=15)
hb=m.recv_match(type='HEARTBEAT', blocking=True, timeout=5)
assert hb is not None and not hb.base_mode & 128, 'armed'
m.mav.command_long_send(m.target_system, m.target_component, mavutil.mavlink.MAV_CMD_PREFLIGHT_REBOOT_SHUTDOWN, 0, 1, 0,0,0,0,0,0)" || return 1
  sleep 8
  for i in $(seq 1 30); do
    timeout 6 python3 -c "
from pymavlink import mavutil
m=mavutil.mavlink_connection('/dev/ttyACM0', baud=921600); m.wait_heartbeat(timeout=4)" 2>/dev/null && return 0
    sleep 3
  done
  return 1
}
for method in exit sws-r de-wsr greedy+ls; do
  for uav in $(python3 -c "import json;print(' '.join(str(d['uav']) for d in json.load(open('out/r20_$method.json'))['dispatches']))"); do
    tag="${method}_u${uav}"
    [ -f logs/$tag.ok ] && continue
    for attempt in 1 2 3; do
      echo "$(date +%T) $tag attempt $attempt" | tee -a logs/run.log
      until reboot_board; do echo "$(date +%T) reboot not possible yet, waiting" | tee -a logs/run.log; sleep 30; done
      timeout 900 python3 sim/hil/hil_fly.py out/r20_$method.json --uav $uav --out logs/$tag.a$attempt.jsonl \
        --climb-timeout 150 --land-timeout 300 > logs/$tag.a$attempt.txt 2>&1
      rc=$?
      if [ $rc -eq 0 ] && grep -q 'mission window flown' logs/$tag.a$attempt.txt; then
        cp logs/$tag.a$attempt.jsonl logs/$tag.jsonl; echo "attempt $attempt" > logs/$tag.ok
        echo "$(date +%T) $tag ok: $(tail -1 logs/$tag.a$attempt.txt)" | tee -a logs/run.log; break
      fi
      echo "$(date +%T) $tag FAILED rc=$rc: $(tail -2 logs/$tag.a$attempt.txt | tr '\n' ' ')" | tee -a logs/run.log
      sleep 20
    done
  done
done
echo "$(date +%T) ALL DONE" | tee -a logs/run.log
