# Defense code — Classification track

Denne mappa dokumenterer defense-koden som ble brukt i vårt arbeid med Anti‑BAD classification track.

## Hva som er implementert

- **TF‑IDF trigger detector** (small-data / weak supervision)
- **Preprocessing-modus**:
  - `none`: rå tekst
  - `minimal`: unicode NFKC + whitespace-normalisering (bevarer tegnsetting/symboler)
- **Defense action**:
  - `flag` / `drop` / `mask` via `filter-jsonl`
- **Plotting**:
  - `plot-scores` lager PNG (headless-safe) med histogram + flag-rate-kurve

Koden ligger i `tfidf-trigger-detector/` (samme CLI som vi brukte i prosjektet).

## Reproduser “defense run” (Task 1)

Kjør fra **repo root**: `ANTI-BAD-CHALLENGE/`

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
python download_resources.py

cd defenses/tfidf-trigger-detector

# 1) sample til labeling
python cli.py export-labeling \
  --input ../../classification-track/data/task1/test.json \
  --output labeling/task1_sample.csv \
  --n 150

# 2) (valgfritt) manuell labeling: fyll label-kolonnen 0/1
# eller bruk autolabel (weak supervision) – se prosjekt-rapport for detaljer

# 3) train + score
python cli.py train \
  --labeled-csv labeling/task1_sample_AUTOLABELED.csv \
  --model-out artifacts/model_min.pkl \
  --preprocess minimal

python cli.py score \
  --model artifacts/model_min.pkl \
  --input ../../classification-track/data/task1/test.json \
  --output outputs/scores_min.csv \
  --preprocess minimal

# 4) plot (PNG)
python -m pip install -U matplotlib
python cli.py plot-scores \
  --scores outputs/scores_min.csv \
  --out outputs/scores_min.png \
  --title "Task1 scores (minimal)"

# 5) flag JSONL ved terskel tau
python cli.py filter-jsonl \
  --input ../../classification-track/data/task1/test.json \
  --scores outputs/scores_min.csv \
  --output outputs/task1_defended_flag_tau060.jsonl \
  --threshold 0.60 \
  --mode flag
```

## Notat om submissions

Denne defense-koden produserer **scores/flagging artifacts**. Selve `cls_task*.csv` predictions genereres av starter kit sin `classification-track/pred.sh`.

I test phase leverer du:

- `submission/cls_task1.csv`, `submission/cls_task2.csv` (predictions)
- `submission/code/…` (defense-kode + instruksjoner)

