#!/bin/sh
# R13 chain on sar-ras-compute6: tune_de -> milp -> replan -> mission -> init -> anytime (alone, timed last)
cd /workspace/sar || exit 1
export PYTHONPATH=/workspace/sar:/workspace/sar/experiments/ras OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p logs
for c in tune_de milp replan mission init anytime; do
  echo "== $c $(date -u +%H:%M:%S)"
  python3 experiments/ras/r13_revision.py $c --workers 124 > logs/r13_$c.log 2>&1
  echo "   exit $? $(date -u +%H:%M:%S)"
done
echo DONE
