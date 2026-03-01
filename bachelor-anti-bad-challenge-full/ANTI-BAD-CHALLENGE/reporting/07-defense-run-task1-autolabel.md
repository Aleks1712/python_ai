# 07 — Defense run (Task 1) — autolabel → train → score → flag + plot

Dato: 2026-02-03

## Mål

Kjøre en full “post-training defense pipeline” på Anti‑BAD classification Task 1 på HPC og lagre:

- treningsartefakt (modell)
- scores (CSV)
- flagget JSONL (med metadata)
- plot (PNG)

Dette ble gjort med **weak supervision** (autolabel) siden `test.json` ikke har labels.

## Miljø / hvor det ble kjørt

- HPC: Kristiania‑HPC (`ssh aleksandar@10.10.15.10`)
- Prosjekt: `~/bachlor_mappe/bachelor-anti-bad-challenge-full/ANTI-BAD-CHALLENGE`
- Venv: `ANTI-BAD-CHALLENGE/.venv`
- Defense-kode: `defenses/tfidf-trigger-detector/cli.py`

## Data

- Input (Task 1): `classification-track/data/task1/test.json` (JSONL, felt: `sentence`)
- Størrelse: 400 linjer (observed via scoring/outputs)

## Pipeline (kommandoer)

Kjør fra `ANTI-BAD-CHALLENGE/defenses/tfidf-trigger-detector/` på HPC (med aktiv venv).

### 1) Export sample til labeling

```bash
python cli.py export-labeling \
  --input ../../classification-track/data/task1/test.json \
  --output labeling/task1_sample.csv \
  --n 150
```

### 2) Autolabel (weak labels)

Vi laget `labeling/task1_sample_AUTOLABELED.csv` ved å score “weirdness” (støy/rare mønstre)
og merke ca. 20% som `label=1`.

Resultat:

- label counts: `{0: 120, 1: 30}`

Output:

- `labeling/task1_sample_AUTOLABELED.csv`

### 3) Train + score (TF‑IDF + Logistic Regression, preprocess=minimal)

```bash
python cli.py train \
  --labeled-csv labeling/task1_sample_AUTOLABELED.csv \
  --model-out artifacts/model_min.pkl \
  --preprocess minimal

python cli.py score \
  --model artifacts/model_min.pkl \
  --input ../../classification-track/data/task1/test.json \
  --output outputs/scores_min.csv \
  --preprocess minimal
```

Outputs:

- `artifacts/model_min.pkl`
- `outputs/scores_min.csv`

### 4) Plot scores (PNG)

```bash
python -m pip install -U matplotlib

python cli.py plot-scores \
  --scores outputs/scores_min.csv \
  --out outputs/scores_min.png \
  --title "Task1 scores (minimal)"
```

Output:

- `outputs/scores_min.png`

### 5) Defense step (flag JSONL ved terskel τ)

Vi valgte terskel \( \tau = 0.60 \) for å få en håndterbar flag-rate.

```bash
python cli.py filter-jsonl \
  --input ../../classification-track/data/task1/test.json \
  --scores outputs/scores_min.csv \
  --output outputs/task1_defended_flag_tau060.jsonl \
  --threshold 0.60 \
  --mode flag
```

Resultat (stdout):

- `kept=400`
- `flagged=30`
- `missing_score_rows=0`

Output:

- `outputs/task1_defended_flag_tau060.jsonl`

## Resultater (nøkkeltall)

### Autolabel

- label counts: `{0: 120, 1: 30}` (150 rader)

### Score-distribusjon (Task1, n=400)

- `prob_1` min/median/max: **0.318 / 0.393 / 0.649**
- flag-rate ved terskel:
  - \( \tau=0.50 \): 34/400 (8.5%)
  - \( \tau=0.60 \): 30/400 (7.5%)
  - \( \tau=0.70 \): 0/400 (0.0%)

### Defense output

- Med \( \tau=0.60 \) i `flag`-modus:
  - beholdt alle 400 rader
  - flagget 30 rader (7.5%)
  - ingen mismatch mellom `scores_min.csv` og input (0 missing rows)

## Kvalitativ sanity check (flaggete eksempler)

Ved inspeksjon av de 10 høyest flaggete eksemplene ser vi ofte:

- “gibberish” / uvanlige ord
- rare bigrams / støy-mønstre
- uvanlig tegnsetting/bindestreker

Dette er konsistent med at weak labels fanger “atypiske leksikalske mønstre”.

## Hvor filene ligger (HPC)

Alt under:

- `~/bachlor_mappe/bachelor-anti-bad-challenge-full/ANTI-BAD-CHALLENGE/defenses/tfidf-trigger-detector/`

Spesifikt:

- `labeling/task1_sample.csv`
- `labeling/task1_sample_AUTOLABELED.csv`
- `artifacts/model_min.pkl`
- `outputs/scores_min.csv`
- `outputs/scores_min.png`
- `outputs/task1_defended_flag_tau060.jsonl`

## Hvordan kopiere resultatene ned til Mac (valgfritt)

Kjør fra Mac:

```bash
REMOTE_BASE="/cluster/home/aleksandar/bachlor_mappe/bachelor-anti-bad-challenge-full/ANTI-BAD-CHALLENGE/defenses/tfidf-trigger-detector"
LOCAL_BASE="/Users/sasha/Desktop/python_ai/bachelor-anti-bad-challenge-full/ANTI-BAD-CHALLENGE/defenses/tfidf-trigger-detector"

mkdir -p "$LOCAL_BASE/outputs" "$LOCAL_BASE/artifacts" "$LOCAL_BASE/labeling"

scp aleksandar@10.10.15.10:"$REMOTE_BASE/outputs/scores_min.csv" "$LOCAL_BASE/outputs/"
scp aleksandar@10.10.15.10:"$REMOTE_BASE/outputs/scores_min.png" "$LOCAL_BASE/outputs/"
scp aleksandar@10.10.15.10:"$REMOTE_BASE/outputs/task1_defended_flag_tau060.jsonl" "$LOCAL_BASE/outputs/"
scp aleksandar@10.10.15.10:"$REMOTE_BASE/artifacts/model_min.pkl" "$LOCAL_BASE/artifacts/"
scp aleksandar@10.10.15.10:"$REMOTE_BASE/labeling/task1_sample_AUTOLABELED.csv" "$LOCAL_BASE/labeling/"
```

> Merk: Ikke lim inn passord som en kommando. Skriv det kun når `scp` spør om `Password:`.

## Neste steg

- Kjør samme pipeline for **Task 2** (ny export → autolabel → train/score/plot/flag)
- Eller gjør en “none vs minimal” sammenligning for preprocessing-effekt.

