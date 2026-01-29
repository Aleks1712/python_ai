# 02 — Anti-BAD: Classification Task 1

Dato: 2026-01-29

## Mål

Generere prediksjoner for Classification Task 1 og lagre som `submission/cls_task1.csv`.

## Kommando / kjøring (HPC)

Fra `ANTI-BAD-CHALLENGE/`:

```bash
# hvis du bruker sbatch:
sbatch run_cls_task1.sbatch

# eller manuelt fra en Slurm-jobb:
cd classification-track
bash pred.sh 1
```

## Resultat (fyll inn)

- Slurm job-id:
- `sacct` (State/ExitCode/Elapsed):
- Output-fil:
  - `submission/cls_task1.csv` (eksisterer? størrelse?)

## Sanity checks (anbefalt)

```bash
ls -la submission/cls_task1.csv
python - <<'PY'
import pandas as pd
p="submission/cls_task1.csv"
df=pd.read_csv(p)
print("shape:", df.shape)
print("columns:", df.columns.tolist())
print(df.head())
print("unique labels (sorted):", sorted(df[df.columns[-1]].unique()))
PY
```

## Feil og fiks (fyll inn)

- Hva feilet?
- Hva var årsaken?
- Hva gjorde du for å fikse?

## Neste steg

- Når Task 1 er verifisert, oppdater `00-index.md` til ✅.

