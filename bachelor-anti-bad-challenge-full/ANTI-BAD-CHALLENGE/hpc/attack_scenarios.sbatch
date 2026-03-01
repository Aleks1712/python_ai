#!/usr/bin/env bash
#SBATCH --job-name=attack_scenarios
#SBATCH --partition=HGXQ
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=60G
#SBATCH --time=04:00:00
#SBATCH --output=logs/attack_scenarios_%j.out
#SBATCH --error=logs/attack_scenarios_%j.err

set -euo pipefail
REPO="$HOME/bachlor_mappe/bachelor-anti-bad-challenge-full/ANTI-BAD-CHALLENGE"
cd "$REPO"
mkdir -p logs reporting/attack_scenarios
source .venv_hpc/bin/activate

echo "== Attack Scenarios: $(date -Is)"
nvidia-smi || true

python reporting/attack_scenarios.py

echo "== DONE: $(date -Is)"
