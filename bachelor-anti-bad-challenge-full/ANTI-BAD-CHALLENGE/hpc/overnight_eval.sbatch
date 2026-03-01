#!/usr/bin/env bash
#SBATCH --job-name=antibad_overnight
#SBATCH --partition=HGXQ
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=60G
#SBATCH --time=10:00:00
#SBATCH --output=logs/overnight_%j.out
#SBATCH --error=logs/overnight_%j.err

set -euo pipefail

REPO="$HOME/bachlor_mappe/bachelor-anti-bad-challenge-full/ANTI-BAD-CHALLENGE"
cd "$REPO"

mkdir -p logs reporting

# Prefer HPC venv if present
if [[ -f ".venv_hpc/bin/activate" ]]; then
  source ".venv_hpc/bin/activate"
elif [[ -f ".venv/bin/activate" ]]; then
  source ".venv/bin/activate"
else
  echo "ERROR: no venv found (.venv_hpc or .venv). Create one first."
  exit 1
fi

echo "== START: $(date -Is)"
echo "== HOST: $(hostname)"
echo "== PWD:  $(pwd)"

# Sanity: show GPU if available (won't fail job if unavailable)
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi || true

# One entrypoint for the whole evaluation suite.
bash reporting/run_eval_all.sh

# Optional: write a short human-readable summary from produced CSVs.
python reporting/summarize_eval.py || true

echo "== DONE: $(date -Is)"

