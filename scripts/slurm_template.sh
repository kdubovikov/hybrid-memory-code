#!/usr/bin/env bash
# Generic Slurm launcher for one GPU experiment (one model and draw per job). Fill in your own account, partition and time.
#   sbatch scripts/slurm_template.sh python -m experiments.ladders.masked_state_swap_deltarule.run_swap --help
#SBATCH --job-name=hybridmem
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.log
##SBATCH --account=<your account>
##SBATCH --partition=<your GPU partition>
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source .venv/bin/activate
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export NVIDIA_TF32_OVERRIDE=0
"$@"
