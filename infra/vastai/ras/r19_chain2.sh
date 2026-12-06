#!/bin/sh
# R19 completion run (2 Dec 2026): the four stages side by side on one 128-core box.
# Stage 1 resumes from the partial file of box 63512481 (only the tasks it lacks are run).
cd /workspace/sar || exit 1
export PYTHONPATH=/workspace/sar:/workspace/sar/experiments/ras OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p logs
run() { name=$1; shift; ( python3 -W ignore experiments/ras/r19_sws.py "$@" > logs/$name.log 2>&1; echo "$name exit $? $(date -u +%H:%M:%S)" >> logs/r19_chain2.log ) & }
echo "start $(date -u +%H:%M:%S)" >> logs/r19_chain2.log
run r19_replan_s5000_resume replan --base-seed 5000 --workers 7 --skip-from /workspace/sar/r19_partial_s5000.jsonl
run r19_replan_s1000 replan --base-seed 1000 --workers 72
run r19_mission_s5000 mission --base-seed 5000 --workers 24
run r19_mission_s1000 mission --base-seed 1000 --workers 24
wait
echo "DONE $(date -u +%H:%M:%S)" >> logs/r19_chain2.log
touch /workspace/sar/R19_DONE
