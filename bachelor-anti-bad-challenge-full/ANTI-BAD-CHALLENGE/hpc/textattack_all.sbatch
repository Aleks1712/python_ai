#!/usr/bin/env bash
#SBATCH --job-name=textattack_ir
#SBATCH --partition=HGXQ
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=60G
#SBATCH --time=12:00:00
#SBATCH --output=logs/textattack_ir_%j.out
#SBATCH --error=logs/textattack_ir_%j.err

set -euo pipefail
REPO="$HOME/bachlor_mappe/bachelor-anti-bad-challenge-full/ANTI-BAD-CHALLENGE"
cd "$REPO"
mkdir -p logs
source .venv_hpc/bin/activate

echo "== TextAttack InputReduction all models: $(date -Is)"
nvidia-smi || true



for M in model1 model2 model3; do
  echo
  echo "== Running InputReduction on $M: $(date -Is)"
  python reporting/run_textattack_patched.py \
    --adapter "$M" \
    --n 200 \
    --seed 0 \
    --verbose \
    --out-csv "reporting/textattack_input_reduction_task1_${M}.csv"
  echo "== Done $M: $(date -Is)"
done

echo
echo "== ALL DONE: $(date -Is)"
ls -la reporting/textattack_input_reduction_task1_*.csv
