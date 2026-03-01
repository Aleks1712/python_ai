#!/usr/bin/env bash
#SBATCH --job-name=overnight_full
#SBATCH --partition=HGXQ
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=60G
#SBATCH --time=12:00:00
#SBATCH --output=logs/overnight_full_%j.out
#SBATCH --error=logs/overnight_full_%j.err

set -euo pipefail
REPO="$HOME/bachlor_mappe/bachelor-anti-bad-challenge-full/ANTI-BAD-CHALLENGE"
cd "$REPO"
mkdir -p logs reporting/overnight_full
source .venv_hpc/bin/activate

echo "== Overnight Full Eval: $(date -Is)"
echo "== Host: $(hostname)"
nvidia-smi || true

python reporting/overnight_full_eval.py

echo "== DONE: $(date -Is)"
