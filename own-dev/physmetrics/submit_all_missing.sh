#!/bin/bash
# Cancel phys Slurm jobs and submit block chains for every incomplete model/campaign.
set -euo pipefail
REPO=/home/alancelin/repos/earth2studio
PY=/lustre/fsw/portfolios/coreai/projects/coreai_climate_earth2/users/alancelin/uv/envs/earth2-physmetrics/bin/python
SUBMIT="${REPO}/own-dev/physmetrics/submit_phys_campaign.sh"
echo "Cancelling queued/running phys-* jobs (this account)..."
mapfile -t IDS < <(squeue -u "$USER" -h -o '%i %j' | awk '$2 ~ /^phys-/ {print $1}')
if ((${#IDS[@]} > 0)); then
  scancel "${IDS[@]}"
  sleep 5
fi
submit() {
  local model="$1" camp="$2" blocks="$3"
  if "${PY}" "${REPO}/own-dev/physmetrics/run_physmetrics.py" --campaign "${camp}" --model "${model}" --complete-check 2>/dev/null; then
    echo "skip ${camp} ${model} (complete)"
    return 0
  fi
  echo "submit ${camp} ${model} blocks=${blocks}"
  bash "${SUBMIT}" "${model}" "${camp}" "${blocks}"
}
# 14d (8 GPU): conservative block counts from measured per-DI cost.
submit wn2 14d 4
submit aurora 14d 3
submit fcn3 14d 2
submit atlas 14d 2
# 4mo (8 GPU): skip aurora if complete (48 failed ICs still count as finished).
submit wn2 4mo 2
submit atlas 4mo 2
submit sfno 4mo 3
submit fcn3 4mo 2
bash "${REPO}/own-dev/physmetrics/submit_phys_overflow_chains.sh"
bash "${REPO}/own-dev/physmetrics/submit_phys_finalize.sh"