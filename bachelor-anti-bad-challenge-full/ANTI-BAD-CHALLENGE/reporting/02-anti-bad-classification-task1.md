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

Status bekreftet på HPC (fra `ANTI-BAD-CHALLENGE/`):

- Output-fil finnes:
  - `submission/cls_task1.csv`
  - Filstørrelse: 806 bytes
  - Timestamp i `ls`: `Jan 29 00:56`

Kommando som ble brukt:

```bash
ls -la submission/cls_task1.csv submission/cls_task2.csv
```

## Sanity check (kjørt)

Pandas-sjekk fra HPC:

- `shape: (400, 1)`
- `columns: ['label']`
- `unique labels`: `[0, 1]`

Eksempel på de første radene:

```
   label
0      1
1      0
2      1
3      1
4      0
```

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

