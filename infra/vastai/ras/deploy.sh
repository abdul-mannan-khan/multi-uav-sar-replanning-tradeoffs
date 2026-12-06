#!/bin/sh
# Sync the code to a sar-ras-* instance and record which commit it is: deploy.sh HOST
# Writes /workspace/sar/CODE_COMMIT (commit hash, "-dirty" if synced paths have
# uncommitted changes); experiments/ras/common.git_commit() reads it on the instance.
set -e
host="$1"
cd "$(dirname "$0")/../../.."
c=$(git rev-parse HEAD)
[ -n "$(git status --porcelain sar_coverage_planner experiments test sim/airsim infra)" ] && c="$c-dirty"
ssh -n "$host" "mkdir -p /workspace/sar/sim/airsim && rm -rf /workspace/sar/sim/airsim/px4/px4 /workspace/sar/px4 /workspace/sar/terrain /workspace/sar/fly_sar_missions.py"
rsync -az --exclude __pycache__ --exclude results sar_coverage_planner test experiments infra "$host:/workspace/sar/"
rsync -az --exclude __pycache__ --exclude results sim/airsim/px4 sim/airsim/fly_sar_missions.py sim/airsim/terrain "$host:/workspace/sar/sim/airsim/"
ssh -n "$host" "echo $c > /workspace/sar/CODE_COMMIT"
echo "deployed $c -> $host"
