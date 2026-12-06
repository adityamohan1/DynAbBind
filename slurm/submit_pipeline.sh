#!/usr/bin/env bash
# Submit the full pipeline with dependencies:
#   prep (CPU) -> simulate (GPU array, one task per replica) -> analyze+figures (CPU)
#
# usage: slurm/submit_pipeline.sh path/to/config.yaml [n_replicas] [gpu_partition]
set -euo pipefail
CFG=$(readlink -f "$1")
NREP=${2:-3}
GPU_PART=${3:-gpu-common}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
LOGDIR=$(dirname "$CFG")/slurm_logs
export DYNABBIND_ROOT=$ROOT
mkdir -p "$LOGDIR"

j1=$(sbatch --parsable -J dynabbind-prep -o "$LOGDIR/prep_%j.out" \
     "$ROOT/slurm/cpu_stage.sbatch" prep "$CFG")
j2=$(sbatch --parsable -J dynabbind-md -p "$GPU_PART" --array=0-$((NREP-1)) \
     -o "$LOGDIR/md_%A_%a.out" --dependency=afterok:$j1 \
     "$ROOT/slurm/md_replica.sbatch" "$CFG")
j3=$(sbatch --parsable -J dynabbind-analysis -o "$LOGDIR/analysis_%j.out" \
     --dependency=afterok:$j2 "$ROOT/slurm/cpu_stage.sbatch" analyze "$CFG")
j4=$(sbatch --parsable -J dynabbind-figs -o "$LOGDIR/figures_%j.out" \
     --dependency=afterok:$j3 "$ROOT/slurm/cpu_stage.sbatch" figures "$CFG")
echo "prep=$j1  md(array)=$j2  analysis=$j3  figures=$j4"
echo "logs: $LOGDIR"
