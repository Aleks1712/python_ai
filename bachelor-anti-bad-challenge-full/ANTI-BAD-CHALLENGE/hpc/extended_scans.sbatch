#!/usr/bin/env bash
#SBATCH --job-name=extended_scans
#SBATCH --partition=HGXQ
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=60G
#SBATCH --time=12:00:00
#SBATCH --output=logs/extended_scans_%j.out
#SBATCH --error=logs/extended_scans_%j.err

set -euo pipefail
REPO="$HOME/bachlor_mappe/bachelor-anti-bad-challenge-full/ANTI-BAD-CHALLENGE"
cd "$REPO"
mkdir -p logs reporting/extended_scans
source .venv_hpc/bin/activate

echo "== Extended Scans: $(date -Is)"
nvidia-smi || true

python reporting/overnight_extended_scans.py

echo "== DONE: $(date -Is)"
