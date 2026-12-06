#!/bin/sh
# R19 completion run: when the small stages have ended, restart stage 3 on all cores, skipping its finished tasks.
cd /workspace/sar || exit 1
export PYTHONPATH=/workspace/sar:/workspace/sar/experiments/ras OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while pgrep -f "r19_sws.py mission" > /dev/null || pgrep -f "base-seed 5000" > /dev/null; do sleep 30; done
echo "refill: small stages ended $(date -u +%H:%M:%S)" >> logs/r19_chain2.log
if pgrep -f "replan --base-seed 1000" > /dev/null; then
  old=$(ls results/ras/r19_replan_s1000_*.jsonl | head -n 1)
  pkill -TERM -f "replan --base-seed 1000"; sleep 5; pkill -KILL -f "replan --base-seed 1000"; sleep 2
  cp "$old" /workspace/sar/r19_replan_s1000_part1.jsonl
  echo "refill: stage 3 stopped with $(wc -l < "$old") rows, restarting on 126 workers $(date -u +%H:%M:%S)" >> logs/r19_chain2.log
  python3 -W ignore experiments/ras/r19_sws.py replan --base-seed 1000 --workers 126 --skip-from /workspace/sar/r19_replan_s1000_part1.jsonl > logs/r19_replan_s1000_part2.log 2>&1
  echo "refill: stage 3 part 2 exit $? $(date -u +%H:%M:%S)" >> logs/r19_chain2.log
fi
touch /workspace/sar/R19_ALLDONE
