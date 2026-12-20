#!/bin/bash
#SBATCH --job-name=train_diffusion
#SBATCH --output=logs/%x_%j.log
#SBATCH --error=logs/%x_%j.log
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=72:00:00
#SBATCH --partition=newton
#SBATCH --account=cslab
#SBATCH --gres=gpu:1
#SBATCH --exclude=newton5
#
# Conditional diffusion surrogate (training/train_diffusion.py) on cross4_seed42.
#   diskres sbatch ... -- --job-name=s42_diff --export=ALL,RUN_DIR=training/runs/s42_diff jobs/train_diffusion.slurm
#   smoke: EXTRA="--max_steps 200 --val_max_designs 3"
# newton5 excluded: the env's PyTorch has no sm_120 kernels.

cd "$SLURM_SUBMIT_DIR"
source env/bin/activate
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTHONUNBUFFERED=1
ulimit -n 65536
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python -m training.train_diffusion --run_dir "${RUN_DIR:-training/runs/s42_diff}" ${EXTRA:-}
