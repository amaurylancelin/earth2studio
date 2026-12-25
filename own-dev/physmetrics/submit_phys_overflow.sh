#!/bin/bash
# Submit extra block chains for incomplete model/campaign pairs (never scancels jobs).
set -euo pipefail
REPO=/home/alancelin/repos/earth2studio
PY=/lustre/fsw/portfolios/coreai/projects/coreai_climate_earth2/users/alancelin/uv/envs/earth2-physmetrics/bin/python
SUBMIT="${REPO}/own-dev/physmetrics/submit_phys_campaign.sh"
RUN="${REPO}/own-dev/physmetrics/run_physmetrics.py"
LOG=/lustre/fsw/portfolios/coreai/projects/coreai_climate_earth2/users/alancelin/other-devs/physmetrics/logs

submit() {
  local model="$1" camp="$2" blocks="$3"
  if "${PY}" "${RUN}" --campaign "${camp}" --model "${model}" --complete-check 2>/dev/null; then
    echo "skip ${camp} ${model} (complete)"
    return 0
  fi
  echo "overflow ${camp} ${model} blocks=${blocks}"
  bash "${SUBMIT}" "${model}" "${camp}" "${blocks}"
}

bash "${REPO}/own-dev/physmetrics/submit_phys_overflow_chains.sh"

"${PY}" "${RUN}" --campaign 14d --html-only
"${PY}" "${RUN}" --campaign 4mo --html-only
echo "overflow pass finished $(date -Is)"