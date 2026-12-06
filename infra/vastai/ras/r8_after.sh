#!/bin/sh
# After the main chain: R8 held-out confirmation.
cd /workspace/sar || exit 1
export LC_ALL=C.UTF-8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while kill -0 "$(cat /workspace/chain.log.pid)" 2>/dev/null; do sleep 30; done
python3 experiments/ras/r8_heldout.py --workers ${W:-120} || exit 1
echo R8_DONE
