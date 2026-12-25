#!/bin/bash
# Queue overflow block chains after each primary manifest tail (no scancel).
set -euo pipefail
REPO=/home/alancelin/repos/earth2studio
PY=/lustre/fsw/portfolios/coreai/projects/coreai_climate_earth2/users/alancelin/uv/envs/earth2-physmetrics/bin/python
SUBMIT="${REPO}/own-dev/physmetrics/submit_phys_campaign.sh"
RUN="${REPO}/own-dev/physmetrics/run_physmetrics.py"
LOG=/lustre/fsw/portfolios/coreai/projects/coreai_climate_earth2/users/alancelin/other-devs/physmetrics/logs
OVERFLOW_BLOCKS="${OVERFLOW_BLOCKS:-2}"
shopt -s nullglob
for manifest in "${LOG}"/phys-{14d,4mo}-*.manifest; do
  base="$(basename "${manifest}")"
  [[ "${base}" == *-overflow.manifest ]] && continue
  [[ "${base}" == phys-finalize* ]] && continue
  camp_model="${base#phys-}"
  camp_model="${camp_model%.manifest}"
  if [[ "${camp_model}" == 14d-* ]]; then
    camp=14d
    model="${camp_model#14d-}"
  elif [[ "${camp_model}" == 4mo-* ]]; then
    camp=4mo
    model="${camp_model#4mo-}"
  else
    echo "unknown manifest ${base}" >&2
    continue
  fi
  overflow="${LOG}/phys-${camp}-${model}-overflow.manifest"
  if [[ -f "${overflow}" ]]; then
    echo "have overflow ${camp} ${model}"
    continue
  fi
  if "${PY}" "${RUN}" --campaign "${camp}" --model "${model}" --complete-check 2>/dev/null; then
    echo "skip overflow ${camp} ${model} (already complete)"
    continue
  fi
  tail="$(awk '{print $4}' "${manifest}" | tail -1)"
  if [[ -z "${tail}" ]]; then
    echo "no tail job in ${manifest}" >&2
    continue
  fi
  echo "overflow chain ${camp} ${model} after ${tail} blocks=${OVERFLOW_BLOCKS}"
  if ! bash "${SUBMIT}" "${model}" "${camp}" "${OVERFLOW_BLOCKS}" "${tail}" "overflow"; then
    echo "overflow submit failed for ${camp} ${model} (likely QOS job limit); retry later" >&2
    rm -f "${overflow}"
  fi
done