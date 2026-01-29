# 01 — HPC setup (kort logg)

Dato: 2026-01-29

## Mål

Kjøre Anti-BAD prediction på Kristiania-HPC (Slurm), og skrive output til `submission/*.csv`.

## Miljø / plassering

- Prosjektmappe (HPC): `~/bachlor_mappe/bachelor-anti-bad-challenge-full/ANTI-BAD-CHALLENGE`
- Virtuelt miljø: `.venv` (aktivert med `source .venv/bin/activate`)
- GPU-partisjon: `HGXQ` (H200)

## Slurm: Task 1 script (brukes som mal)

Fil: `run_cls_task1.sbatch`

- Kjøring:
  - `cd ~/bachlor_mappe/bachelor-anti-bad-challenge-full/ANTI-BAD-CHALLENGE`
  - `source .venv/bin/activate`
  - `cd classification-track`
  - `bash pred.sh 1`

- Robust Hugging Face cache/download (for å unngå timeouts):
  - `HF_HOME="$HOME/.cache/huggingface"`
  - `HF_HUB_ENABLE_HF_TRANSFER=1`
  - `HF_HUB_ETAG_TIMEOUT=300`
  - `HF_HUB_DOWNLOAD_TIMEOUT=3600`

## Notater / typiske ting du så

- `squeue` kan vise “Invalid job id specified” etter at jobben er ferdig.
- `sacct` er best for “fasit” (State + ExitCode + tid).

## Neste steg

- Lag en egen `run_cls_task2.sbatch` (hvis du vil ha “én fil per task”), eller kjør Task 2 direkte via `bash pred.sh 2` i Slurm.
- Oppdater `02-anti-bad-classification-task1.md` med status for `cls_task1.csv`.

