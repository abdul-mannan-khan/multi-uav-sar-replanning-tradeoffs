#!/bin/sh
# After the R9 chain: two-stage ablation under the R9 protocol.
cd /workspace/sar/experiments/ras || exit 1
export LC_ALL=C.UTF-8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while kill -0 "$(cat /workspace/r9.log.pid)" 2>/dev/null; do sleep 30; done
timeout 900 python3 r9_revision.py ablation --quick --workers 8 > /workspace/r9b_smoke.log 2>&1 || { echo SMOKE_FAILED; tail -20 /workspace/r9b_smoke.log; exit 1; }
rm -f ../../results/ras/r9_ablation_quick*
python3 r9_revision.py ablation --workers ${W:-120} || exit 1
echo R9B_DONE
