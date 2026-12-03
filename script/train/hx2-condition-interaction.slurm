#!/bin/bash
#SBATCH --job-name=cliff-condition
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --partition=small
#SBATCH --output=process/hpc_log/%x-%j.out
#SBATCH --error=process/hpc_log/%x-%j.err

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
PYTHON_BIN="${PYTHON_BIN:-python}"
CHECKPOINT="${CHECKPOINT:-params/checkpoints/3-RXN/ckpts.epoch=27-val_accuracy_loss=0.36.ckpt}"
BASELINE_DIR="${BASELINE_DIR:-process/pathway}"

cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT/other/src:$PROJECT_ROOT/other"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"

if [[ ! -f "$CHECKPOINT" ]]; then
    mkdir -p "$(dirname "$CHECKPOINT")"
    curl --fail --location --retry 2 \
        --output "$CHECKPOINT" https://ndownloader.figshare.com/files/52862570
fi
echo "0aa68e2e93570f9afcb5071a020b50ec  $CHECKPOINT" | md5sum --check --status

"$PYTHON_BIN" script/preprocess/generate-z-tree.py \
    --checkpoint "$CHECKPOINT" \
    --output "$BASELINE_DIR"

"$PYTHON_BIN" script/preprocess/make-benchmark-splits.py \
    --output process/benchmark/doyle

for fold in 0 1 2; do
    "$PYTHON_BIN" script/train/train-condition-interaction.py \
        --fold-dir "process/benchmark/doyle/fold_${fold}" \
        --baseline-dir "$BASELINE_DIR" \
        --output "result/condition_interaction/fold_${fold}" \
        --epochs 200 \
        --hidden-width 128 \
        --dropout 0.1 \
        --learning-rate 0.001 \
        --weight-decay 0.0001 \
        --seed 0
done
