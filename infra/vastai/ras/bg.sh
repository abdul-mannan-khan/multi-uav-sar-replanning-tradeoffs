#!/bin/sh
# Start a detached job on the instance: bg.sh LOGFILE CMD [ARGS...]
log="$1"; shift
cd /workspace/sar || exit 1
export LC_ALL=C.UTF-8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
setsid nohup "$@" > "$log" 2>&1 < /dev/null &
echo $! > "$log.pid"
echo "started pid $(cat "$log.pid") -> $log"
