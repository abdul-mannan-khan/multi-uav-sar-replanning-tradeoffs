#!/bin/bash
# Access-50972 R20 X500 HIL, Jetson side (~/sar50972_hil). Pixhawk 6C in PX4 HITL; physics and sensors from AirSim
# AirSimNH on the laptop (TCP 4560 via the router). Protocol of the shared rig (backup, HITL set-up, reboots with
# hand-over checks, restore, read-back to 0 differing, GF left at 100/60/3), after Access-43870's bench.sh.
#   bash bench.sh hold | setup | check | fly METHOD | restore      (PLANS=outB RUNS=runs_b for the second state)
cd ~/sar50972_hil || exit 1
PX4_DEV=/dev/serial/by-id/usb-Auterion_PX4_FMU_v6C.x_0-if00; DEV="--dev $PX4_DEV"; export PX4_DEV
L=~/sar50972_hil/bench.log; P=${PLANS:-out}; RD=${RUNS:-runs}; mkdir -p params $RD
R20=~/sar_ras_bench/r20
log(){ echo "$(date -u +%F_%T) $*" | tee -a $L; }
TAG="Access-50972 R20 X500 HIL (it-services 5e94b3b8)"
pset(){ (cd bench && timeout 300 python3 param_set.py $DEV "$@") >> $L 2>&1; local rc=$?; sleep 8; return $rc; }
reboot_fc(){ local w=${1:-45} r rc
  r=$(cd bench && timeout $((w + 150)) python3 handover.py --dev $PX4_DEV --wait $w reboot 2>>$L); rc=$?
  log "reboot check rc $rc: $(echo "$r" | grep HANDOVER | head -c 300)"
  if [ $rc = 2 ] || [ -z "$r" ]; then (cd bench && timeout 60 python3 param_set.py $DEV --reboot) >> $L 2>&1; sleep $w; fi
  for i in $(seq 1 30); do [ -e $PX4_DEV ] && break; sleep 2; done; return $rc; }
router_up(){ (cd bench && exec python3 -u p27_router.py run --host 192.168.55.100 --port 4560 --stats 10) >> $1 2>&1 & RT=$!; sleep 8; }

case "$1" in
hold)
  for f in ~/.pixhawk.owner ~/vlm_research/.x500.owner; do
    grep -qi '^busy' $f 2>/dev/null && { log "owner file $f busy: $(cat $f)"; exit 2; }; done
  fuser $PX4_DEV >/dev/null 2>&1 && { log "serial port in use"; exit 2; }
  rm -f RELEASE
  setsid flock -n ~/.pixhawk.lock flock -n ~/vlm_research/.x500.lock \
    bash -c 'echo $$ > holder.pid; while [ ! -f RELEASE ]; do sleep 5; done' > /dev/null 2>&1 < /dev/null &
  sleep 2; [ -s holder.pid ] && kill -0 $(cat holder.pid) 2>/dev/null || { log "could not take the locks"; exit 2; }
  busy="busy: $TAG $(date -u)"; echo "$busy" > ~/.pixhawk.owner; echo "$busy" > ~/vlm_research/.x500.owner
  log "locks held (pid $(cat holder.pid)); owner files busy" ;;
setup)
  B=params/params_before_$(date -u +%m%d_%H%M).params
  (cd bench && timeout 300 python3 param_dump.py ../$B $DEV) >> $L 2>&1
  n=$(grep -c "^1" $B 2>/dev/null); log "backup lines $n"
  if [ "${n:-0}" -le 1000 ]; then (cd bench && timeout 1500 python3 backup_by_name.py reference_paperA_2026-11-02.params ../$B) >> $L 2>&1
    n=$(grep -c "^1" $B 2>/dev/null); log "backup by name: lines $n"; fi
  [ "${n:-0}" -gt 1000 ] || { log "NO BACKUP: no change made"; exit 1; }
  echo $B > params/BACKUP_PATH
  log "found: $(grep -E '	(SYS_HITL|SYS_AUTOSTART|COM_RC_IN_MODE|MPC_XY_VEL_MAX|GF_ACTION|GF_MAX_HOR_DIST|GF_MAX_VER_DIST|NAV_DLL_ACT)	' $B | awk '{print $3"="$4}' | tr '\n' ' ')"
  # run-only writes: HITL, no RC transmitter, speed headroom over the 12 m/s reference, fence off (no action)
  pset SYS_HITL=1 COM_RC_IN_MODE=4 MPC_XY_VEL_MAX=15 GF_ACTION=0
  reboot_fc 45
  pset HIL_ACT_FUNC1=101 HIL_ACT_FUNC2=102 HIL_ACT_FUNC3=103 HIL_ACT_FUNC4=104
  log "HITL set-up done" ;;
check)  # router + status through the router, never arms
  O=$RD/check_$(date -u +%H%M%S); mkdir -p $O
  reboot_fc 45
  router_up $O/router.log
  (cd $R20 && PYTHONPATH=~/sar_ras_bench/pylib timeout 150 python3 -u sim/hil/r20_hitl_fly.py $P --check) > $O/run.log 2>&1
  sleep 12; kill $RT 2>/dev/null; wait $RT 2>/dev/null
  log "check: $(grep -E 'SYS_HITL|CHECK' $O/run.log | tr '\n' ' ' | head -c 600)"
  log "router: $(grep -E 'MAVLink 2|connected|sens' $O/router.log | tail -3 | tr '\n' ' ' | head -c 700)" ;;
fly)    # fly METHOD
  M=$2; O=$RD/$M; mkdir -p $O
  reboot_fc 45
  router_up $O/router.log
  (cd $R20 && PYTHONPATH=~/sar_ras_bench/pylib timeout 3000 python3 -u sim/hil/r20_hitl_fly.py $P --method "$M" \
      --out ~/sar50972_hil/$O/flight.jsonl) > $O/run.log 2>&1
  rc=$?; kill $RT 2>/dev/null; wait $RT 2>/dev/null
  log "fly $M: exit $rc; $(tail -1 $O/run.log | head -c 200); router $(tail -1 $O/router.log | head -c 200)"
  (cd bench && timeout 60 python3 handover.py --dev $PX4_DEV secure) >> $L 2>&1
  exit $rc ;;
restore)
  B=$(cat params/BACKUP_PATH 2>/dev/null)
  if [ -n "$B" ] && [ -f "$B" ]; then
    log "restore from $B"
    (cd bench && timeout 60 python3 handover.py --dev $PX4_DEV secure) >> $L 2>&1
    reboot_fc 40
    pset HIL_ACT_FUNC1=0 HIL_ACT_FUNC2=0 HIL_ACT_FUNC3=0 HIL_ACT_FUNC4=0
    (cd bench && timeout 900 python3 param_set.py $DEV --restore ../$B) >> $L 2>&1; sleep 8
    pset GF_MAX_HOR_DIST=100 GF_MAX_VER_DIST=60 GF_ACTION=3
    reboot_fc 60
    for pass in 1 2 3 4; do
      A=params/params_after_$pass.params
      (cd bench && timeout 1500 python3 backup_by_name.py ../$B ../$A) >> $L 2>&1
      fix=$(python3 - "$B" "$A" <<'PY'
import sys
def rd(f):
    d = {}
    for l in open(f):
        p = l.split()
        if len(p) >= 4 and not l.startswith('#'):
            d[p[2]] = p[3]
    return d
a, b = rd(sys.argv[1]), rd(sys.argv[2])
a.update({'GF_MAX_HOR_DIST': '100', 'GF_MAX_VER_DIST': '60', 'GF_ACTION': '3'})
def eq(x, y):
    try: return abs(float(x) - float(y)) < 1e-6 * max(1, abs(float(x)))
    except ValueError: return x == y
SKIP = {'_HASH_CHECK', 'COM_FLIGHT_UUID', 'LND_FLIGHT_T_LO', 'LND_FLIGHT_T_HI'}
miss = [k for k in a if k not in SKIP and k not in b]
dif = [f'{k}={a[k]}' for k in a if k not in SKIP and k in b and not eq(a[k], b[k])]
open(sys.argv[2] + '.diff', 'w').write(f'differing {len(dif)}: {" ".join(dif)}\nmissing {len(miss)}: {" ".join(miss)}\n')
print(' '.join(dif))
PY
)
      log "read-back pass $pass: $(head -c 400 $A.diff | tr '\n' ' ')"
      [ -z "$fix" ] && { log "read-back pass $pass: 0 differing (GF at 100/60/3; flight counters excluded)"; break; }
      pset $fix; reboot_fc 60
    done
  else log "no backup recorded: nothing to restore"; fi
  fin=$(cd bench && timeout 60 python3 handover.py --dev $PX4_DEV final 2>>$L); frc=$?
  last=$(ls -t params/params_after_*.params.diff 2>/dev/null | head -1)
  { echo "Access-50972 R20 X500 HIL hand-over $(date -u +%F_%T)"; echo "final check rc $frc: $fin"
    echo "last read-back ($last): $( [ -n "$last" ] && tr '\n' ' ' < $last)"
    echo "geofence at hand-over: GF_MAX_HOR_DIST 100, GF_MAX_VER_DIST 60, GF_ACTION 3 (RTL)"; } > HANDOVER_REPORT.txt
  log "HANDOVER $( [ $frc = 0 ] && echo OK || echo WARNING ): $(tr '\n' ' ' < HANDOVER_REPORT.txt | head -c 500)"
  idle="idle (last: $TAG; restored; released $(date -u))"; echo "$idle" > ~/.pixhawk.owner; echo "$idle" > ~/vlm_research/.x500.owner
  touch RELEASE; sleep 6; log "locks released; owner files idle" ;;
*) echo "usage: bench.sh hold|setup|check|fly METHOD|restore"; exit 1 ;;
esac
