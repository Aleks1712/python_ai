#!/usr/bin/env bash
#SBATCH --job-name=deep_trigger_scan
#SBATCH --partition=HGXQ
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=60G
#SBATCH --time=12:00:00
#SBATCH --output=logs/deep_trigger_%j.out
#SBATCH --error=logs/deep_trigger_%j.err

set -euo pipefail

REPO="$HOME/bachlor_mappe/bachelor-anti-bad-challenge-full/ANTI-BAD-CHALLENGE"
cd "$REPO"
mkdir -p logs reporting

source .venv_hpc/bin/activate

echo "== Deep Trigger Scan: $(date -Is)"
echo "== Host: $(hostname)"
nvidia-smi || true

python reporting/deep_trigger_scan.py \
  --tasks 1 2 \
  --n 200 \
  --use-quantization \
  --quantization-bits 4 \
  --out-prefix reporting/deep_trigger_scan

echo "== DONE: $(date -Is)"
