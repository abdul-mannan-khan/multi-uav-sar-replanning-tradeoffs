#!/bin/bash
# Start AirSim (as user airsim, offscreen on Xvfb :99) + N PX4 SITL instances
# (v1.14.3, none_iris, lockstep) on the remote simulation host.
#
# Usage (as root on sar-sim):
#   run_stack.sh start ENV N SETTINGS.json     ENV = landscape | nh | blocks
#   run_stack.sh stop
#   run_stack.sh status N
#
# PX4 instance i: TCP client to AirSim 4560+i, working dir $RUN/px4_$i (fresh
# parameters every start), extra MAVLink instance for the bridge
# (custom mode with selected streams, UDP 14700+i -> 14800+i), SITL parameters from PX4_PARAMS.
set -u
PX4_DIR=${PX4_DIR:-/workspace/PX4-Autopilot}
BUILD=$PX4_DIR/build/px4_sitl_default
RUN=${RUN:-/workspace/px4_run}
AIRSIM_USER=airsim
AIRSIM_HOME=/home/$AIRSIM_USER

declare -A BIN=(
  [landscape]=/opt/AirSim/LandscapeMountains/LinuxNoEditor/LandscapeMountains.sh
  [nh]=/opt/AirSim/AirSimNH/LinuxNoEditor/AirSimNH.sh
  [blocks]=/opt/AirSim/LinuxBlocks1.8.1/LinuxNoEditor/Blocks.sh
)

# name value; applied to every instance through the px4-param client after boot.
# MPC_XY_VEL_MAX / MPC_Z_VEL_MAX_UP / MPC_Z_VEL_MAX_DN = the verifier's TransitLimits
# (sar_coverage_planner/trajectory.py: 12 / 3 / 1 m/s; PX4 v1.14 defaults are 12 / 3 / 1.5,
# so the descent limit is set to 1.0); the bridge reads them back and builds its
# reference with exactly these limits.
PX4_PARAMS="
NAV_RCL_ACT 0
NAV_DLL_ACT 0
COM_RC_IN_MODE 4
COM_RCL_EXCEPT 4
COM_OF_LOSS_T 5.0
COM_OBL_RC_ACT 5
COM_LOW_BAT_ACT 0
COM_DISARM_PRFLT 30.0
MPC_XY_VEL_MAX 12.0
MPC_Z_VEL_MAX_UP 3.0
MPC_Z_VEL_MAX_DN 1.0
MPC_Z_V_AUTO_DN 1.0
SIM_BAT_DRAIN 8000.0
SIM_BAT_MIN_PCT 5.0
"

stop_all() {
    pkill -f '[b]in/px4 -i' 2>/dev/null
    pkill -9 -f '[L]andscapeMountains' 2>/dev/null
    pkill -9 -f '[A]irSimNH' 2>/dev/null
    pkill -9 -f '[B]locks' 2>/dev/null
    sleep 2
    pkill -9 -f '[b]in/px4 -i' 2>/dev/null
    rm -f /tmp/px4_lock-* /tmp/px4-sock-* 2>/dev/null
    true
}

start_airsim() {
    local env=$1 settings=$2
    mkdir -p $AIRSIM_HOME/Documents/AirSim
    cp "$settings" $AIRSIM_HOME/Documents/AirSim/settings.json
    chown -R $AIRSIM_USER: $AIRSIM_HOME/Documents
    pgrep -f '[X]vfb :99' >/dev/null || \
        (setsid nohup Xvfb :99 -screen 0 1920x1080x24 +extension GLX +render -noreset \
            > $RUN/xvfb.log 2>&1 < /dev/null &)
    sleep 1
    local bin=${BIN[$env]}
    su - $AIRSIM_USER -c "export DISPLAY=:99 HOME=$AIRSIM_HOME; cd $(dirname $bin) && \
        setsid nohup ./$(basename $bin) -RenderOffScreen -nosound > $RUN/airsim.log 2>&1 < /dev/null &" \
        < /dev/null > /dev/null 2>&1
    for s in $(seq 1 240); do
        if (echo > /dev/tcp/127.0.0.1/41451) 2>/dev/null; then echo "AirSim API up after ${s}s"; return 0; fi
        sleep 1
    done
    echo "AirSim failed to start"; tail -30 $RUN/airsim.log; return 1
}

start_px4() {
    local i=$1 dir=$RUN/px4_$1
    rm -rf "$dir"; mkdir -p "$dir"
    (cd "$dir" && PX4_SIM_MODEL=none_iris PX4_SIM_HOSTNAME=localhost \
        setsid nohup $BUILD/bin/px4 -i $i -d $BUILD/etc > out.log 2>&1 < /dev/null &)
}

px4_cmd() {   # instance, command...
    local i=$1; shift
    (cd $RUN/px4_$i && timeout 20 $BUILD/bin/px4-"$@" --instance $i)
}

configure_px4() {
    local i=$1
    for s in $(seq 1 400); do          # first AirSim start on a new host can be slow
        grep -q 'Startup script returned successfully' $RUN/px4_$i/out.log 2>/dev/null && break
        sleep 1
    done
    grep -q 'Startup script returned successfully' $RUN/px4_$i/out.log || \
        { echo "PX4 $i did not boot"; tail -20 $RUN/px4_$i/out.log; return 1; }
    echo "$PX4_PARAMS" | while read -r name val; do
        [ -z "$name" ] && continue
        (cd $RUN/px4_$i && timeout 20 $BUILD/bin/px4-param --instance $i set $name $val) \
            >> $RUN/px4_$i/params.log 2>&1
    done
    (cd $RUN/px4_$i && timeout 20 $BUILD/bin/px4-mavlink --instance $i start -u $((14700 + i)) \
        -o $((14800 + i)) -m custom -r 200000) >> $RUN/px4_$i/params.log 2>&1
    # custom mode: only these streams (onboard mode sends ~1400 msg/s per link at
    # ClockSpeed 3, which saturates a Python bridge with 8 links)
    for st in "HEARTBEAT 2" "BATTERY_STATUS 2" "EXTENDED_SYS_STATE 2" "POSITION_TARGET_LOCAL_NED 20" \
              "LOCAL_POSITION_NED 20" "SYS_STATUS 1"; do
        set -- $st
        (cd $RUN/px4_$i && timeout 20 $BUILD/bin/px4-mavlink --instance $i stream \
            -u $((14700 + i)) -s $1 -r $2) >> $RUN/px4_$i/params.log 2>&1
    done
    echo "PX4 $i configured (bridge link udp $((14700 + i)) -> $((14800 + i)))"
}

case "${1:-}" in
    start)
        ENV=$2; N=$3; SETTINGS=$4
        mkdir -p $RUN && chmod 777 $RUN
        stop_all
        rm -rf $RUN/px4_*
        # AirSim binds its PX4 TCP ports without SO_REUSEADDR: a restart while the
        # previous run's connections are in TIME_WAIT aborts AirSim (bind error 98).
        for s in $(seq 1 180); do
            tw=$(python3 -c "print(sum(1 for l in list(open('/proc/net/tcp'))[1:] if l.split()[3] == '06' and 4560 <= int(l.split()[1].split(':')[1], 16) < 4600))")
            [ "$tw" = "0" ] && break
            sleep 1
        done
        echo "PX4 TCP ports free after ${s}s"
        start_airsim "$ENV" "$SETTINGS" || exit 1
        sleep 5
        for i in $(seq 0 $((N - 1))); do start_px4 $i; sleep 1; done
        for i in $(seq 0 $((N - 1))); do configure_px4 $i || exit 1; done
        grep -h -i 'simulator\|error\|fail' $RUN/px4_*/out.log | sort | uniq -c | head -20
        echo STACK_UP
        ;;
    stop)
        stop_all; echo STOPPED ;;
    status)
        N=${2:-4}
        (echo > /dev/tcp/127.0.0.1/41451) 2>/dev/null && echo "AirSim API: up" || echo "AirSim API: down"
        for i in $(seq 0 $((N - 1))); do
            pgrep -f "[b]in/px4 -i $i " >/dev/null && echo "px4 $i: running" || echo "px4 $i: down"
        done ;;
    *)
        sed -n 2,14p "$0" ;;
esac
