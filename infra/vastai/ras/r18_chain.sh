#!/bin/sh
# R18 chain on sar-ras-r18: tune -> test (selected configs) -> sens -> replan (longest last)
cd /workspace/sar || exit 1
export PYTHONPATH=/workspace/sar:/workspace/sar/experiments/ras OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p logs
echo "== tune $(date -u +%H:%M:%S)"
python3 experiments/ras/r18_access_rev.py tune --workers 120 > logs/r18_tune.log 2>&1; echo "   exit $?"
T=$(ls -t results/ras/r18_tune_2*.jsonl | head -1)
echo "== test $(date -u +%H:%M:%S) ($T)"
python3 experiments/ras/r18_access_rev.py test --tune-file "$T" --workers 120 > logs/r18_test.log 2>&1; echo "   exit $?"
for c in sens replan; do
  echo "== $c $(date -u +%H:%M:%S)"
  python3 experiments/ras/r18_access_rev.py $c --workers 120 > logs/r18_$c.log 2>&1
  echo "   exit $? $(date -u +%H:%M:%S)"
done
echo DONE $(date -u +%H:%M:%S)
touch /workspace/sar/R18_DONE
