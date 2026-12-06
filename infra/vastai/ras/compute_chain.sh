#!/bin/sh
# sar-ras-compute: R1 benchmark -> R3 ablations -> R5 deconfliction -> R4 PPO re-evaluation.
cd /workspace/sar || exit 1
export LC_ALL=C.UTF-8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W=${W:-120}
python3 experiments/ras/r1_benchmark.py --workers $W || exit 1
python3 experiments/ras/r3_ablation.py --workers $W || exit 1
python3 experiments/ras/r5_deconfliction.py --workers $W || exit 1
python3 experiments/ras/r4_ppo.py --models models/ppo_N5_s1.zip models/ppo_N5_s2.zip \
  models/ppo_N10_s1.zip models/ppo_N10_s2.zip models/ppo_N20_s0.zip \
  --train-logs models/train/*.jsonl || exit 1
echo COMPUTE_CHAIN_DONE
