#!/bin/bash
# Template SLURM job: edit the lines marked EDIT for your cluster, then: sbatch scripts/slurm_job.sh
#SBATCH --job-name=emossl
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=emossl-%j.out
#SBATCH --requeue
##SBATCH --partition=EDIT_PARTITION
##SBATCH --account=EDIT_ACCOUNT

set -euo pipefail
echo "job $SLURM_JOB_ID on $(hostname) | $(date)"
nvidia-smi -L || true

# EDIT: activate the Python environment that has PyTorch (CUDA) and requirements.txt installed, e.g.
# module load cuda
# source ~/envs/emossl/bin/activate

# EDIT if you want other folders; keep SER_OUT_DIR the same for every run so finished folds are reused.
export SER_DATA_DIR="${SER_DATA_DIR:-$HOME/ser/data}"
export SER_OUT_DIR="${SER_OUT_DIR:-$HOME/ser/results}"
# export HF_HOME=$HOME/.cache/huggingface   # shared model cache, if needed

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
bash scripts/run_all.sh
echo "finished $(date)"
