#!/bin/bash
# Submit one short Slurm job that runs after all current block-chain tails finish.
set -euo pipefail
REPO=/home/alancelin/repos/earth2studio
ROOT=/lustre/fsw/portfolios/coreai/projects/coreai_climate_earth2/users/alancelin/other-devs/physmetrics
JOBS="${ROOT}/jobs"
LOG="${ROOT}/logs"
OVERFLOW="${REPO}/own-dev/physmetrics/submit_phys_overflow.sh"
mkdir -p "${JOBS}" "${LOG}"
MARKER="${LOG}/phys-finalize.submitted"
if [[ -f "${MARKER}" ]]; then
  echo "finalize already submitted: $(cat "${MARKER}")"
  exit 0
fi
mapfile -t TAILS < <(
  for manifest in "${LOG}"/phys-*.manifest; do
    [[ -f "${manifest}" ]] || continue
    [[ "${manifest}" == *finalize* ]] && continue
    [[ "${manifest}" == *-overflow.manifest ]] && continue
    awk '{print $4}' "${manifest}" | tail -1
  done | sort -u
)
if ((${#TAILS[@]} == 0)); then
  echo "no manifests yet; skip finalize"
  exit 0
fi
DEP="$(IFS=:; echo "${TAILS[*]}")"
SCRIPT="${JOBS}/phys-finalize.sh"
cat > "${SCRIPT}" <<EOF
#!/bin/bash
#SBATCH -A coreai_climate_earth2
#SBATCH -p interactive
#SBATCH -N 1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH -t 00:45:00
#SBATCH -J phys-finalize
#SBATCH -o ${LOG}/%x-%j.out
#SBATCH -e ${LOG}/%x-%j.err
set -euo pipefail
for _try in \$(seq 1 48); do
  if bash ${OVERFLOW}; then
    exit 0
  fi
  sleep 600
done
exit 1
EOF
chmod +x "${SCRIPT}"
JOB_ID="$(sbatch --parsable --dependency=afterany:"${DEP}" "${SCRIPT}")"
echo "finalize job ${JOB_ID} depends on ${#TAILS[@]} tail job(s): ${DEP}" | tee "${MARKER}"