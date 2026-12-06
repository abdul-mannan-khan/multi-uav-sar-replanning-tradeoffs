#!/bin/sh
# Local watcher for R21: when the chain finishes or fails, fetch results and logs, verify, destroy the instance.
#   nohup setsid sh infra/vastai/ras/r21_watch.sh INSTANCE_ID > results/ras/r21_watch.log 2>&1 &
ID="$1"; H=sar-ras-r21
cd "$(dirname "$0")/../../.." || exit 1
START=$(date +%s)
while :; do
  S=$(ssh -n -o ConnectTimeout=25 $H 'cd /workspace/sar; if [ -f R21_DONE ]; then echo DONE; elif [ "$(pgrep -fc "r21_ppo_masked.p[y]")" = 0 ] && [ "$(pgrep -fc "r21_chai[n]")" = 0 ]; then echo DEAD; else echo RUN; fi' 2>/dev/null)
  NOW=$(date +%s)
  [ "$S" = DONE ] || [ "$S" = DEAD ] && break
  [ $((NOW - START)) -gt 50400 ] && { S=TIMEOUT; break; }     # 14 h hard limit
  sleep 120
done
echo "state $S $(date -u +%F\ %T)"
mkdir -p results/ras/r21_logs
rsync -az $H:/workspace/sar/logs/ $H:/workspace/sar/logs_r21_chain.log results/ras/r21_logs/ 2>&1 | tail -1
rsync -az --include 'r21_ppo_masked_*.jsonl' --include 'r21_work/' --include 'r21_work/curve_*' --include 'r21_work/stop_*' --exclude '*' $H:/workspace/sar/results/ras/ results/ras/ 2>&1 | tail -1
STOPK=$(cat results/ras/r21_work/stop_N*.json 2>/dev/null | tr '\n' ' ')
echo "stops: $STOPK"
if [ "$S" = DONE ]; then      # keep the final policies as well
  for n in 5 10 20; do k=$(python3 -c "import json;print(json.load(open('results/ras/r21_work/stop_N$n.json'))['k'])"); rsync -az "$H:/workspace/sar/results/ras/r21_work/ckpt_N${n}_s*_k${k}.zip" results/ras/r21_work/ 2>&1 | tail -1; done
fi
R=$(ls results/ras/r21_ppo_masked_*.jsonl 2>/dev/null | tail -1)
echo "result file: $R ($(wc -l < "$R" 2>/dev/null) lines); curves: $(ls results/ras/r21_work/curve_* 2>/dev/null | wc -l)"
if [ "$S" = DONE ] && [ -s "$R" ] || [ "$S" != DONE ] && [ "$(ls results/ras/r21_logs | wc -l)" -gt 0 ]; then
  echo y | vastai destroy instance "$ID" | tail -1
else
  echo "NOT destroyed: fetch incomplete"
fi
echo "watcher end $(date -u +%F\ %T)"
