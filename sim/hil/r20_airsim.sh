#!/bin/bash
# R20 laptop side, run under resman: AirSim 1.8.1 AirSimNH with one PX4 HITL vehicle (TCP 4560 on the USB-network
# address) + ground-truth logger.   resman run -m 5G -g 3G -n airsim-hitl-50972 -- bash sim/hil/r20_airsim.sh OUT
# Stops when OUT/STOP exists or free RAM < 1.2 GB. Kills only its own AirSim (own process group).
HERE=$(cd "$(dirname "$0")" && pwd); O=$(realpath -m "$1"); mkdir -p $O; rm -f $O/STOP
cd ~/airsim_hil/AirSimNH/LinuxNoEditor
setsid ./AirSimNH.sh -RenderOffscreen -nosound -NoVSync -ResX=640 -ResY=360 -settings=$HERE/r20_airsim_settings.json > $O/airsim.log 2>&1 < /dev/null &
AP=$!
trap 'kill -- -$AP 2>/dev/null; sleep 3; kill -9 -- -$AP 2>/dev/null' EXIT
for i in $(seq 1 120); do ss -ltn | grep -q ':4560' && break; sleep 2; done
echo "$(date +%T) AirSim listening: $(ss -ltn | grep -E ':4560|:41451' | awk '{print $4}' | tr '\n' ' ')"
~/sim_bins/airsim_venv/bin/python -u $HERE/r20_air_log.py $O > $O/air_log.txt 2>&1 &
LP=$!
while [ ! -f $O/STOP ]; do
  FREE=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
  [ "$FREE" -lt 1200 ] && { echo "$(date +%T) low RAM ${FREE} MB: stopping"; touch $O/STOP; }
  kill -0 $AP 2>/dev/null || { echo "$(date +%T) AirSim exited"; touch $O/STOP; }
  sleep 5
done
kill $LP 2>/dev/null
echo "$(date +%T) stopped"
