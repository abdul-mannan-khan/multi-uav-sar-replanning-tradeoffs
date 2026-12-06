#!/bin/bash
# reboot the Pixhawk, wait for its heartbeat, then fly one HIL window: run_window.sh UAV T0 T1 OUT
cd ~/sar_ras_bench/hil
timeout 30 python3 -c "
from pymavlink import mavutil
m=mavutil.mavlink_connection('/dev/ttyACM0', baud=921600); hb=m.wait_heartbeat(timeout=15)
assert not hb.base_mode & 128
m.mav.command_long_send(m.target_system, m.target_component, mavutil.mavlink.MAV_CMD_PREFLIGHT_REBOOT_SHUTDOWN, 0, 1, 0,0,0,0,0,0)"
sleep 8
until timeout 5 python3 -c "
from pymavlink import mavutil
m=mavutil.mavlink_connection('/dev/ttyACM0', baud=921600); m.wait_heartbeat(timeout=4)" 2>/dev/null; do sleep 3; done
timeout 400 python3 hil_fly.py demo_m13_b16000.json --uav $1 --t0 $2 --t1 $3 --out $4
