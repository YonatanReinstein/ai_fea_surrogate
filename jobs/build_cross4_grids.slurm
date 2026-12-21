#!/bin/bash
#SBATCH --job-name=cross4_grids
#SBATCH --partition=public
#SBATCH --cpus-per-task=1
#SBATCH --mem=10G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.log
#SBATCH --error=logs/%x_%A_%a.log
#
# Varied-grid dsig dataset (datasets/build_cross4_grids_dataset.py), darwin CPU array on one
# claim queue. Peak memory: 2 GB at 8x9, 18 GB / 4 min at 15x15; a task takes only designs that
# fit its --mem. Run --init once first, and jobs/archive_grids.sh on newton while it runs.
# darwin's Slurm counts CPUs only: it does NOT enforce or reserve --mem, and 120 tasks once filled
# socrates' 515 GB. Pin a node and keep sum(--mem) well below its FREE memory (free -g), e.g.
#   --nodelist=protagoras: small grids --array=0-23 --mem=10G, all grids --array=100-107 --mem=23G
# Do not use galileo3,newton8 (their /tmp has been full).
cd "$SLURM_SUBMIT_DIR"; source env/bin/activate
IRIT_BIN=/home/ryonatan/ai_fea_surrogate/irit/bin
export PATH="$IRIT_BIN:$PATH" IRIT_PATH="$IRIT_BIN/"
export IRIT_TMP=/tmp/irit_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}; mkdir -p "$IRIT_TMP"
trap 'rm -rf "$IRIT_TMP"' EXIT
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export CROSS4_LOAD_PAD_THICKNESS=0 CROSS4_PAD_THICKNESS=0.1 FEA_LOAD_MODE=tile_nodes FEA_LOAD_WEIGHT=pyramid FEA_LOAD_N=5e7
unset FEA_MESH_RES CROSS4_LEG_RULE FEA_LOAD_ROW CROSS4_FIXED_END_RADIUS TOPOPT_KS_EXCLUDE
python -u -m datasets.build_cross4_grids_dataset --root "${ROOT:?}" --throttle_gb 150 \
    --mem_gb "$(awk "BEGIN{print ${SLURM_MEM_PER_NODE}/1024 - 0.5}")"
