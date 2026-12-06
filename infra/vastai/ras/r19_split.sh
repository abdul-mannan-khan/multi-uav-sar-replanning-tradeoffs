#!/bin/sh
# R19 completion run, stage 3 split (2 Dec): the first process (72 workers) keeps the N = 100 tasks; a second process
# runs N = 5 and 20 on the free cores. When every N = 100 task is in the first file, the first process is stopped.
# Merge rule for the analysis: first file -> rows with n_uavs == 100 only; second file -> everything.
cd /workspace/sar || exit 1
export PYTHONPATH=/workspace/sar:/workspace/sar/experiments/ras OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
A=$(ls results/ras/r19_replan_s1000_*.jsonl | head -n 1)
echo "split: N=5,20 of stage 3 started on 44 workers $(date -u +%H:%M:%S); first file $A" >> logs/r19_chain2.log
( python3 -W ignore experiments/ras/r19_sws.py replan --base-seed 1000 --ns 5,20 --workers 44 > logs/r19_replan_s1000_small.log 2>&1
  echo "split: N=5,20 exit $? $(date -u +%H:%M:%S)" >> logs/r19_chain2.log ) &
while pgrep -f "replan --base-seed 1000 --workers 72" > /dev/null; do
  k=$(python3 -c "
import json,sys
n=0
for l in open('$A'):
    try: d=json.loads(l)
    except ValueError: continue
    n+= d.get('n_uavs')==100 and d.get('method')=='de-wsr 4000' and d.get('seed')==4
print(n)")
  if [ "$k" -ge 630 ]; then
    pkill -TERM -f "replan --base-seed 1000 --workers 72"; sleep 5; pkill -KILL -f "replan --base-seed 1000 --workers 72"
    echo "split: all 630 N=100 tasks in first file, first process stopped $(date -u +%H:%M:%S)" >> logs/r19_chain2.log
  fi
  sleep 20
done
wait
while pgrep -f "r19_sws.py mission" > /dev/null; do sleep 20; done
echo "ALLDONE $(date -u +%H:%M:%S)" >> logs/r19_chain2.log
touch /workspace/sar/R19_ALLDONE
