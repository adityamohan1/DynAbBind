#!/usr/bin/env bash
#SBATCH -p gpu-common        # edit for your cluster
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 2-00:00:00
#SBATCH --requeue
# One replica per array task. Production is chunked and restartable: if the job
# hits the wall-time, resubmit (or `scontrol requeue`) and it resumes at the
# last completed chunk.
set -euo pipefail
CFG=$1
ROOT=${DYNABBIND_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}            # repo root (set by submit_pipeline.sh)
PY=${DYNABBIND_PYTHON:-$ROOT/envs/dynabbind/bin/python}           # or: export DYNABBIND_PYTHON=$(which python)
REP=${SLURM_ARRAY_TASK_ID:-0}
nvidia-smi -L || true
cd "$ROOT"
"$PY" -m dynabbind simulate -c "$CFG" -r "$REP"
