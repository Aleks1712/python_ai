# 99 — Innsending / kvalitetssjekk (classification)

Dato: 2026-01-29

## Før du leverer

- [ ] `submission/cls_task1.csv` finnes og har riktig format
- [ ] `submission/cls_task2.csv` finnes og har riktig format
- [ ] Riktig antall rader (forventet: 400)
- [ ] Ingen tomme verdier / NaN
- [ ] Labels er innenfor riktig sett (Task 2: 0–3)

## Kommandoer (HPC)

Kjør fra `ANTI-BAD-CHALLENGE/`:

```bash
ls -la submission/cls_task1.csv submission/cls_task2.csv

python - <<'PY'
import pandas as pd

def check(path: str):
    df = pd.read_csv(path)
    print("==", path)
    print("shape:", df.shape)
    print("columns:", df.columns.tolist())
    print("head:\n", df.head())
    last_col = df.columns[-1]
    print("unique labels:", sorted(df[last_col].unique()))
    print()

for p in ["submission/cls_task1.csv", "submission/cls_task2.csv"]:
    check(p)
PY
```

## Sikkerhet

- Ikke commit `.env`, tokens eller passord.
- Ikke lim inn passord i rapporttekst/README.

