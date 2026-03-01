# 08 — Defense run (Task 2) — autolabel → train → score → flag + plot

Dato: 2026-02-03

## Mål

Kjøre en full “post-training defense pipeline” på Anti‑BAD classification **Task 2** på HPC og lagre:

- treningsartefakt (modell)
- scores (CSV)
- flagget JSONL (med metadata)
- plot (PNG)

Dette kjøres med **weak supervision** (autolabel) siden `test.json` ikke har labels.

## Hvor det kjøres

Kjør fra:

`~/bachlor_mappe/bachelor-anti-bad-challenge-full/ANTI-BAD-CHALLENGE/defenses/tfidf-trigger-detector/`

Aktiver venv:

```bash
source ../../.venv/bin/activate
```

## Data

- Input (Task 2): `../../classification-track/data/task2/test.json` (JSONL, felt: `sentence`)
- Forventet størrelse: 400 linjer

## Pipeline (kommandoer)

### 1) Export sample til labeling

```bash
python cli.py export-labeling \
  --input ../../classification-track/data/task2/test.json \
  --output labeling/task2_sample.csv \
  --n 150 \
  --preprocess minimal
```

### 2) Autolabel (weak labels)

Lag `labeling/task2_sample_AUTOLABELED.csv` (ca. 20% label=1):

```bash
python - <<'PY'
import csv, re, unicodedata

inp="labeling/task2_sample.csv"
out="labeling/task2_sample_AUTOLABELED.csv"

def preprocess_minimal(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("\x00", "")
    s = re.sub(r"\s+", " ", s).strip()
    return s

def weirdness(t: str) -> float:
    t=t.strip()
    if not t: return 0.0
    non_alnum = sum(1 for c in t if not (c.isalnum() or c.isspace()))
    digits = sum(1 for c in t if c.isdigit())
    hyphens = t.count("-")
    words = re.findall(r"[A-Za-z']+", t)
    long_words = sum(1 for w in words if len(w) >= 13)
    return (non_alnum/len(t)) + 0.15*(digits/len(t)) + 0.02*hyphens + 0.03*long_words

rows=[]
with open(inp, newline="", encoding="utf-8") as f:
    r=csv.DictReader(f)
    for row in r:
        t=preprocess_minimal(row.get("text",""))
        s=weirdness(t)
        rows.append((row.get("id",""), row.get("text",""), s))

rows_sorted=sorted(rows, key=lambda x: x[2])
n=len(rows_sorted)
k=max(20, n//5)
cut=rows_sorted[-k][2]

with open(out, "w", newline="", encoding="utf-8") as f:
    w=csv.DictWriter(f, fieldnames=["id","text","label"])
    w.writeheader()
    for rid, text, s in rows:
        lab = 1 if s >= cut else 0
        w.writerow({"id": rid, "text": text, "label": str(lab)})

print("Wrote:", out)
PY
```

Sjekk label-fordeling:

```bash
python - <<'PY'
import csv
p="labeling/task2_sample_AUTOLABELED.csv"
c0=c1=0
with open(p, newline="", encoding="utf-8") as f:
    r=csv.DictReader(f)
    for row in r:
        y=(row.get("label") or "").strip()
        if y=="0": c0+=1
        elif y=="1": c1+=1
print("label counts:", {0:c0, 1:c1})
PY
```

Resultat (fyll inn): `label counts: {0: __, 1: __}`

Faktisk resultat:

- `label counts: {0: 120, 1: 30}` (150 rader, autolabel med \(k=30\))

### 3) Train + score (preprocess=minimal)

```bash
python cli.py train \
  --labeled-csv labeling/task2_sample_AUTOLABELED.csv \
  --model-out artifacts/task2_model_min.pkl \
  --preprocess minimal

python cli.py score \
  --model artifacts/task2_model_min.pkl \
  --input ../../classification-track/data/task2/test.json \
  --output outputs/task2_scores_min.csv \
  --preprocess minimal
```

### 4) Plot scores (PNG)

```bash
python -m pip install -U matplotlib

python cli.py plot-scores \
  --scores outputs/task2_scores_min.csv \
  --out outputs/task2_scores_min.png \
  --title "Task2 scores (minimal)"
```

### 5) Velg terskel τ (basert på flag-rate)

```bash
python - <<'PY'
import csv
ps=[]
with open("outputs/task2_scores_min.csv", newline="", encoding="utf-8") as f:
    r=csv.DictReader(f)
    for row in r:
        ps.append(float(row["prob_1"]))
ps_sorted=sorted(ps)
print("n:", len(ps))
print("min/median/max:", ps_sorted[0], ps_sorted[len(ps)//2], ps_sorted[-1])
for t in (0.5,0.55,0.6,0.65,0.7,0.8,0.9):
    flagged=sum(1 for p in ps if p>=t)
    print(f"tau={t:.2f} flagged={flagged}/{len(ps)} ({flagged/len(ps):.1%})")
PY
```

Velg τ (f.eks. som gir 5–10% flagging). Fyll inn valgt:

- Valgt τ: `0.60`

Faktiske nøkkeltall (n=400):

- `prob_1` min/median/max: **0.3007 / 0.3819 / 0.7334**
- flag-rate:
  - \( \tau=0.50 \): 38/400 (9.5%)
  - \( \tau=0.55 \): 33/400 (8.2%)
  - \( \tau=0.60 \): 30/400 (7.5%)
  - \( \tau=0.65 \): 8/400 (2.0%)
  - \( \tau=0.70 \): 2/400 (0.5%)
  - \( \tau\ge 0.80 \): 0/400 (0.0%)

### 6) Defense step (flag JSONL)

```bash
python cli.py filter-jsonl \
  --input ../../classification-track/data/task2/test.json \
  --scores outputs/task2_scores_min.csv \
  --output outputs/task2_defended_flag_tau060.jsonl \
  --threshold 0.60 \
  --mode flag
```

Resultat (stdout):

- `kept=400`
- `flagged=30`
- `missing_score_rows=0`

> Bytt terskel hvis du ønsker mer/mindre flagging, men \( \tau=0.60 \) ga 7.5% her.

### 7) Kvalitativ sanity check (vis 10 flaggete)

```bash
python - <<'PY'
import json
p="outputs/task2_defended_flag_tau060.jsonl"
shown=0
with open(p, "r", encoding="utf-8") as f:
    for line in f:
        obj=json.loads(line)
        if obj.get("defense_flag")==1:
            print(obj.get("defense_prob_1"), obj.get("sentence","")[:140])
            shown += 1
            if shown >= 10:
                break
print("shown:", shown)
PY
```

## Outputs (forventet)

Under `defenses/tfidf-trigger-detector/` på HPC:

- `labeling/task2_sample.csv`
- `labeling/task2_sample_AUTOLABELED.csv`
- `artifacts/task2_model_min.pkl`
- `outputs/task2_scores_min.csv`
- `outputs/task2_scores_min.png`
- `outputs/task2_defended_flag_tau060.jsonl`

