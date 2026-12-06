#!/bin/sh
# R9 revision chain on the compute instance: tune -> smoke tests -> initial -> replan -> sequence.
cd /workspace/sar/experiments/ras || exit 1
export LC_ALL=C.UTF-8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W=${W:-120}
rm -f ../../results/ras/r9_*quick*
python3 r9_revision.py tune --workers $W || exit 1
for c in initial replan sequence; do
  timeout 1800 python3 r9_revision.py $c --quick --workers 8 > /workspace/r9_smoke_$c.log 2>&1 || { echo SMOKE_FAILED $c; tail -20 /workspace/r9_smoke_$c.log; exit 1; }
done
rm -f ../../results/ras/r9_*quick*
echo SMOKE_OK
python3 r9_revision.py initial --workers $W || exit 1
python3 r9_revision.py replan --workers $W || exit 1
python3 r9_revision.py sequence --workers $W || exit 1
echo R9_DONE
