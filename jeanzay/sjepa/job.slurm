#!/bin/bash
#SBATCH --account=acu@v100
#SBATCH --hint=nomultithread
#SBATCH --ntasks=1
set -uo pipefail
: "${REPO:?}" "${CMD:?}"
if [[ "$CMD" == *"@INDEX@"* ]]; then CMD="${CMD//@INDEX@/${SLURM_ARRAY_TASK_ID:-0}}"; fi
source "$REPO/jeanzay/sjepa/env.sh"; cd "$REPO/surface_jepa"
echo "[$(date +%F' '%T)] job ${SLURM_JOB_ID:-} on $(hostname): $CMD"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
bash -c "set -e; $CMD"; RC=$?
echo "[$(date +%F' '%T)] exit code $RC"
if [ $RC -eq 3 ]; then exit 0; fi       # 3 = time budget reached, the next job of the chain resumes
exit $RC
