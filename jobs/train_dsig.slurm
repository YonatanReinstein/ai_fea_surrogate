#!/bin/bash
#SBATCH --job-name=train_dsig
#SBATCH --output=logs/%x_%j.log
#SBATCH --error=logs/%x_%j.log
#SBATCH --cpus-per-task=10
#SBATCH --mem=128G
#SBATCH --time=72:00:00
#SBATCH --partition=newton
#SBATCH --account=cslab
#SBATCH --gres=gpu:1
#
# Trains the model in training/train_dsig.py; its settings are the constants there.
#   RUN_DIR=training/runs/NAME sbatch jobs/train_dsig.slurm

cd "$SLURM_SUBMIT_DIR"
source env/bin/activate
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTHONUNBUFFERED=1
ulimit -n 65536
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python -m training.train_dsig "${RUN_DIR:?set RUN_DIR=training/runs/NAME}"
