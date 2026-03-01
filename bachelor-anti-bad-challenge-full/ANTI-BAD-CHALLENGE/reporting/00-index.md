# 00 — Index (status)

Dato: 2026-01-29

## Anti-BAD — Classification track

- **Task 2**: ✅ Ferdig (job 847, `COMPLETED 0:0`)
  - Output: `submission/cls_task2.csv` (400 rader, 1 kolonne: `label`, labels 0–3)
  - Detaljer: `03-anti-bad-classification-task2.md`
  - Timeline: `04-terminal-timeline-task2.md`

- **Task 1**: ✅ Ferdig (output verifisert på HPC)
  - Output: `submission/cls_task1.csv` (400 rader, `label`, labels 0–1)
  - Detaljer: `02-anti-bad-classification-task1.md`

## Defenses (small-data)

- **TF‑IDF trigger detector**: ✅ implementert
  - Kode: `../defenses/tfidf-trigger-detector/`
  - Rapport: `05-small-data-ml-strategy-to-code.md`
  - Defense pipeline (flag/drop/mask): `06-defense-pipeline.md`
  - Kjørelogg + resultater (Task 1, autolabel): `07-defense-run-task1-autolabel.md`
  - Kjørelogg (Task 2, autolabel): `08-defense-run-task2-autolabel.md`

## Hurtigkommandoer (HPC)

Kjør fra `ANTI-BAD-CHALLENGE/`:

```bash
ls -la submission/cls_task1.csv submission/cls_task2.csv
python - <<'PY'
import pandas as pd
for p in ["submission/cls_task1.csv", "submission/cls_task2.csv"]:
    try:
        df = pd.read_csv(p)
        print(p, "shape:", df.shape, "columns:", df.columns.tolist())
    except Exception as e:
        print(p, "ERROR:", e)
PY
```

