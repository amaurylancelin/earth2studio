#!/bin/bash
# Submit a fixed chain of 4 h full-node jobs for one model and campaign.
# Usage: submit_phys_campaign.sh <model> <campaign> <block_count> [afterany_job_id] [suffix]
# Chaining is done from the login node only; job scripts never call sbatch.
set -euo pipefail
MODEL="${1:?model}"
CAMPAIGN="${2:?campaign}"
BLOCKS="${3:?block_count}"
DEP_START="${4:-}"
SUFFIX="${5:-}"
GPUS="${GPUS:-8}"
ROOT=/lustre/fsw/portfolios/coreai/projects/coreai_climate_earth2/users/alancelin/other-devs/physmetrics
REPO=/home/alancelin/repos/earth2studio
JOBS="${ROOT}/jobs"
LOG="${ROOT}/logs"
if [[ -n "${SUFFIX}" ]]; then
  MANIFEST="${LOG}/phys-${CAMPAIGN}-${MODEL}-${SUFFIX}.manifest"
else
  MANIFEST="${LOG}/phys-${CAMPAIGN}-${MODEL}.manifest"
fi
mkdir -p "${JOBS}" "${LOG}"
ENV_DIR=/lustre/fsw/portfolios/coreai/projects/coreai_climate_earth2/users/alancelin/uv/envs
NATTEN=/lustre/fsw/portfolios/coreai/projects/coreai_climate_earth2/users/alancelin/uv/overlays/natten-cu126
if [[ "${MODEL}" == "fcn3" ]]; then
  ENV="${ENV_DIR}/earth2-physmetrics.sh"
  PYPATH="${REPO}"
else
  ENV="${ENV_DIR}/earth2-general.sh"
  PYPATH="${REPO}:${NATTEN}"
fi
if [[ "${BLOCKS}" -lt 1 ]]; then
  echo "block_count must be >= 1" >&2
  exit 1
fi
ENTRIES=()
PREV="${DEP_START}"
JOB_PREFIX="phys-${CAMPAIGN}-${MODEL}"
if [[ -n "${SUFFIX}" ]]; then
  JOB_PREFIX="${JOB_PREFIX}-${SUFFIX}"
fi
for index in $(seq 1 "${BLOCKS}"); do
  tag="$(printf '%03d' "${index}")"
  SCRIPT="${JOBS}/${JOB_PREFIX}-block-${tag}.sh"
  cat > "${SCRIPT}" <<EOF
#!/bin/bash
#SBATCH -A coreai_climate_earth2
#SBATCH -p interactive
#SBATCH -N 1
#SBATCH --gpus-per-node=${GPUS}
#SBATCH --cpus-per-task=$((8 * ${GPUS}))
#SBATCH --mem=$((80 * ${GPUS}))G
#SBATCH -t 04:00:00
#SBATCH -J ${JOB_PREFIX}-b${tag}
#SBATCH -o ${LOG}/%x-%j.out
#SBATCH -e ${LOG}/%x-%j.err
set -euo pipefail
cd ${REPO}
set +u
source ${ENV}
set -u
export PYTHONPATH=${PYPATH}\${PYTHONPATH:+:\$PYTHONPATH}
export EARTH2STUDIO_ARRAY_BACKEND=numpy
export PYTHONUNBUFFERED=1
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1
NVIDIA=\$(python -c 'import pathlib,sys; print(pathlib.Path(sys.prefix)/"lib/python3.12/site-packages/nvidia")')
CUDNN=/lustre/fsw/portfolios/coreai/projects/coreai_climate_earth2/users/alancelin/uv/overlays/cudnn912/nvidia
libs=""
for root in "\${CUDNN}" "\${NVIDIA}"; do
  if [[ -d "\${root}" ]]; then
    found=\$(find "\${root}" -type d -name lib | paste -sd: -)
    libs="\${libs:+\${libs}:}\${found}"
  fi
done
if [[ -n "\${libs}" ]]; then
  export LD_LIBRARY_PATH="\${libs}:\${LD_LIBRARY_PATH:-}"
fi
BATCH=""
case ${MODEL} in
  wn2) BATCH="--member-batch 1" ;;
  aurora|atlas) BATCH="--member-batch 2" ;;
esac
status=0
pids=()
for shard in \$(seq 0 $(( ${GPUS} - 1 ))); do
  CUDA_VISIBLE_DEVICES="\${shard}" python own-dev/physmetrics/run_physmetrics.py \\
    --campaign ${CAMPAIGN} --model ${MODEL} \${BATCH} \\
    --shard-index "\${shard}" --shard-count ${GPUS} &
  pids+=(\$!)
done
for pid in "\${pids[@]}"; do
  wait "\${pid}" || status=1
done
python own-dev/physmetrics/run_physmetrics.py --campaign 14d --html-only || true
python own-dev/physmetrics/run_physmetrics.py --campaign 4mo --html-only || true
exit "\${status}"
EOF
  chmod +x "${SCRIPT}"
  if [[ -z "${PREV}" ]]; then
    if ! JOB_ID="$(sbatch --parsable "${SCRIPT}")"; then
      echo "sbatch failed for ${SCRIPT}" >&2
      exit 1
    fi
  else
    if ! JOB_ID="$(sbatch --parsable --dependency=afterany:"${PREV}" "${SCRIPT}")"; then
      echo "sbatch failed for ${SCRIPT}" >&2
      exit 1
    fi
  fi
  ENTRIES+=("block ${tag} job ${JOB_ID} script ${SCRIPT}")
  PREV="${JOB_ID}"
done
printf '%s\n' "${ENTRIES[@]}" > "${MANIFEST}"
echo "submitted ${BLOCKS} blocks for ${MODEL} ${CAMPAIGN}; manifest ${MANIFEST}"