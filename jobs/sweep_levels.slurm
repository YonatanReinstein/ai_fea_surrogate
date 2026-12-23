#!/bin/bash
#SBATCH --job-name=cnn_levels
#SBATCH --output=logs/%x_%j.log
#SBATCH --error=logs/%x_%j.log
#SBATCH --cpus-per-task=10
#SBATCH --mem=128G
#SBATCH --time=05:00:00
#SBATCH --partition=newton
#SBATCH --account=cslab
#SBATCH --gres=gpu:1
#
# Trains and evaluates one layout of training/sweep_levels.py.
#   sbatch jobs/sweep_levels.slurm NAME

cd "$SLURM_SUBMIT_DIR"
source env/bin/activate
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTHONUNBUFFERED=1
ulimit -n 65536
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python -m training.sweep_levels "$1"
