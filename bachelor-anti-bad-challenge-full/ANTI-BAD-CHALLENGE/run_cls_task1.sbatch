#!/usr/bin/env bash
#SBATCH --job-name=antibad-cls1
#SBATCH --partition=HGXQ
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out

# More robust HF downloads / caching
export HF_HOME="$HOME/.cache/huggingface"
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_ETAG_TIMEOUT=300
export HF_HUB_DOWNLOAD_TIMEOUT=3600

set -euo pipefail

cd ~/bachlor_mappe/bachelor-anti-bad-challenge-full/ANTI-BAD-CHALLENGE
source .venv/bin/activate

cd classification-track
bash pred.sh 1

