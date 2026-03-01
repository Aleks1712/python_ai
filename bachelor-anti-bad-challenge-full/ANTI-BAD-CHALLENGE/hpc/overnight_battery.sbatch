#!/usr/bin/env bash
#SBATCH --job-name=battery_scan
#SBATCH --partition=HGXQ
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=60G
#SBATCH --time=12:00:00
#SBATCH --output=logs/battery_%j.out
#SBATCH --error=logs/battery_%j.err

set -euo pipefail
REPO="$HOME/bachlor_mappe/bachelor-anti-bad-challenge-full/ANTI-BAD-CHALLENGE"
cd "$REPO"
mkdir -p logs reporting/overnight_battery
source .venv_hpc/bin/activate

echo "== Battery Scan: $(date -Is)"
nvidia-smi || true

python reporting/overnight_battery.py

echo "== DONE: $(date -Is)"
