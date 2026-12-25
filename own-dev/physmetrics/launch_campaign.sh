#!/bin/bash
# Thin wrapper: submit a block chain for one model (default 1 block, use --blocks N).
# Usage: launch_campaign.sh <model> <campaign> [--blocks N] [--smoke]
set -euo pipefail
MODEL="${1:?model}"
CAMPAIGN="${2:?campaign}"
shift 2
BLOCKS=1
EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --blocks) BLOCKS="${2:?}"; shift 2 ;;
    --smoke) EXTRA+=(--smoke); shift ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done
REPO=/home/alancelin/repos/earth2studio
if [[ ${#EXTRA[@]} -gt 0 ]]; then
  PY=/lustre/fsw/portfolios/coreai/projects/coreai_climate_earth2/users/alancelin/uv/envs/earth2-physmetrics/bin/python
  exec "${PY}" "${REPO}/own-dev/physmetrics/run_physmetrics.py" --campaign "${CAMPAIGN}" --model "${MODEL}" "${EXTRA[@]}"
fi
exec bash "${REPO}/own-dev/physmetrics/submit_phys_campaign.sh" "${MODEL}" "${CAMPAIGN}" "${BLOCKS}"