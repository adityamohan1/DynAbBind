#!/usr/bin/env bash
#SBATCH -p common            # edit for your cluster
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 12:00:00
# usage: sbatch slurm/cpu_stage.sbatch <prep|analyze|figures> config.yaml
set -euo pipefail
STAGE=$1
CFG=$2
ROOT=${DYNABBIND_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}            # repo root (set by submit_pipeline.sh)
PY=${DYNABBIND_PYTHON:-$ROOT/envs/dynabbind/bin/python}           # or: export DYNABBIND_PYTHON=$(which python)
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export OPENMM_CPU_THREADS=${SLURM_CPUS_PER_TASK:-8}
cd "$ROOT"
"$PY" -m dynabbind "$STAGE" -c "$CFG"
