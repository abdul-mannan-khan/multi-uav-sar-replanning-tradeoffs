#!/bin/sh
# R15 connected-coverage chain (preregistered in docs/preregistrations/ACCESS_R15_R16_PREREGISTRATION.md):
# initial -> replan; results in /workspace/sar/results/ras, logs in /workspace/sar/logs
cd /workspace/sar || exit 1
export PYTHONPATH=/workspace/sar:/workspace/sar/experiments/ras OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p logs results/ras
W=${WORKERS:-$(python3 -c "import os;print(len(os.sched_getaffinity(0)) - 4)")}
for c in initial replan; do
  echo "== $c $(date -u +%H:%M:%S) workers=$W"
  python3 experiments/ras/r15_connected.py $c --workers "$W" > logs/r15_$c.log 2>&1
  echo "   exit $? $(date -u +%H:%M:%S)"
done
echo DONE
