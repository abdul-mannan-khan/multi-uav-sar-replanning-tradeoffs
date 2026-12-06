#!/bin/sh
# R19 chain on sar-ras-r19 (prereg docs/preregistrations/R19_SWSR_PREREGISTRATION.md): fresh scenarios first (primary)
cd /workspace/sar || exit 1
export PYTHONPATH=/workspace/sar:/workspace/sar/experiments/ras OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p logs
for job in "replan 5000" "mission 5000" "replan 1000" "mission 1000"; do
  set -- $job
  echo "== $1 s$2 $(date -u +%H:%M:%S)"
  python3 -W ignore experiments/ras/r19_sws.py $1 --base-seed $2 --workers 120 > logs/r19_$1_s$2.log 2>&1
  echo "   exit $? $(date -u +%H:%M:%S)"
done
echo DONE $(date -u +%H:%M:%S)
touch /workspace/sar/R19_DONE
