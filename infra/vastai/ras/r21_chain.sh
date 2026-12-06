#!/bin/sh
# R21 chain: 15 masked-PPO trainings in parallel (3 team sizes x 5 seeds, 8 environments each), then the test.
cd /workspace/sar || exit 1
export PYTHONPATH=/workspace/sar:/workspace/sar/experiments/ras OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p logs
ENVS=${ENVS:-8}
export R21_TORCH_THREADS=${R21_TORCH_THREADS:-6}   # network update; the environments stay single-threaded
echo "== train $(date -u +%F\ %H:%M:%S)"
for n in 5 10 20; do for s in 1 2 3 4 5; do
  OMP_NUM_THREADS=$R21_TORCH_THREADS MKL_NUM_THREADS=$R21_TORCH_THREADS python3 experiments/ras/r21_ppo_masked.py train --n-uavs $n --seed $s --envs $ENVS > logs/r21_N${n}_s${s}.log 2>&1 &
done; done
wait
echo "== test $(date -u +%F\ %H:%M:%S)"
python3 experiments/ras/r21_ppo_masked.py test > logs/r21_test.log 2>&1; echo "   exit $?"
echo DONE $(date -u +%F\ %H:%M:%S)
touch /workspace/sar/R21_DONE
