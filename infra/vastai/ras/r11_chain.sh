#!/bin/sh
# R11 revision chain on sar-ras-compute5: greedy -> replan -> sequence -> anytime (logs in /workspace/sar/logs)
cd /workspace/sar || exit 1
export PYTHONPATH=/workspace/sar:/workspace/sar/experiments/ras OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p logs
for c in greedy replan sequence anytime; do
  echo "== $c $(date -u +%H:%M:%S)"
  python3 experiments/ras/r11_revision.py $c --workers 124 > logs/r11_$c.log 2>&1
  echo "   exit $? $(date -u +%H:%M:%S)"
done
echo DONE
