#!/bin/bash
# Background loop on a login node: submit phys-finalize when QOS job limit allows.
set -euo pipefail
REPO=/home/alancelin/repos/earth2studio
LOG=/lustre/fsw/portfolios/coreai/projects/coreai_climate_earth2/users/alancelin/other-devs/physmetrics/logs
MARKER="${LOG}/phys-finalize.submitted"
RETRY_LOG="${LOG}/phys-finalize-retry.log"
while [[ ! -f "${MARKER}" ]]; do
  if bash "${REPO}/own-dev/physmetrics/submit_phys_finalize.sh" >>"${RETRY_LOG}" 2>&1; then
    echo "finalize submitted $(date -Is)" >>"${RETRY_LOG}"
    exit 0
  fi
  echo "finalize retry $(date -Is)" >>"${RETRY_LOG}"
  sleep 300
done
exit 0