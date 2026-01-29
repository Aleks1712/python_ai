# 03 — Anti-BAD: Classification Task 2 (resultat)

Dato: 2026-01-29

## Mål

Generere prediksjoner for Classification Task 2 og lagre som `submission/cls_task2.csv`.

## Resultat (bekreftet)

- **Slurm job-id**: 847
- **Status**: `COMPLETED` (ExitCode `0:0`)
- **Output**: `submission/cls_task2.csv`

Logg (høydepunkter):

- Track: Classification — Prediction
- Task: 2
- Output: `../submission/cls_task2.csv`
- Base model: `Qwen/Qwen2.5-7B`
- LoRA adapter: `./models/task2/model1`
- Antall test-samples: 400
- “Saved 400 predictions to …/submission/cls_task2.csv”

## Sanity check (kjørt)

Fra terminal-sjekken som ble kjørt på HPC:

- `shape: (400, 1)`
- `columns: ['label']`
- `unique labels`: `0, 1, 2, 3`

Eksempel på de første radene:

```
   label
0      2
1      0
2      2
3      2
4      2
```

## Kommandoer (referanse)

Sanity-checken over ble verifisert med:

```bash
python - <<'PY'
import pandas as pd
p="submission/cls_task2.csv"
df=pd.read_csv(p)
print("shape:", df.shape)
print("columns:", df.columns.tolist())
print(df.head())
print("unique labels (sorted):", sorted(df[df.columns[-1]].unique()))
PY
```

## Ekstra: bekreftet at modellen er cachet (HPC)

Du kjørte også en eksplisitt “download/cache”-sjekk:

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen2.5-7B", local_dir=None)
print("downloaded/cached")
PY
```

Tolkning:

- Hvis dette går raskt, betyr det at **modellen ligger i cache** på HPC (eller at kun små metadata lastes).

## Notater

- Når dette kjøres første gang, kan base-modellen lastes ned og caches automatisk via Hugging Face.
- `sacct` er den tryggeste måten å bekrefte sluttstatus på jobber.

