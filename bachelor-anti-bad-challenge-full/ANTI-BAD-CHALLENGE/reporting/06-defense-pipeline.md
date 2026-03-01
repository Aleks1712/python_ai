# 06 — Defense pipeline (trigger detector → flagg/filtrer/sanitize)

Dato: 2026-01-29

## Mål

Lage en enkel “defense pipeline” dere kan forklare i rapporten og faktisk kjøre i praksis:

- **scan** tekst (score med sannsynlighet)
- **flagge** mistenkelig tekst (med terskel)
- **filtrere** (drop) eller **sanitize** (mask) ved behov

Dette er laget for “small data” (få labels) og er ment som et **forklarbart** supplement rundt baseline/modell.

## Hva vi implementerte

Kode ligger her:

- `defenses/tfidf-trigger-detector/cli.py`

Ny kommando:

- `filter-jsonl`: tar inn en score-CSV fra `score`, og skriver en “defended” JSONL.

## Pipeline (kommandoer)

Kjør fra `ANTI-BAD-CHALLENGE/defenses/tfidf-trigger-detector/`.

### 1) Eksporter labeling-sett (for manuelle labels)

```bash
python cli.py export-labeling \
  --input ../../classification-track/data/task1/test.json \
  --output labeling/task1_sample.csv \
  --n 100
```

Fyll inn `label`-kolonnen i CSV (0/1).

### 2) Tren trigger-detektor (TF‑IDF + Logistic Regression)

```bash
python cli.py train \
  --labeled-csv labeling/task1_sample.csv \
  --model-out artifacts/task1_tfidf_lr.pkl
```

### 3) Score tekst (få `prob_1`)

```bash
python cli.py score \
  --model artifacts/task1_tfidf_lr.pkl \
  --input ../../classification-track/data/task1/test.json \
  --output outputs/task1_scores.csv
```

### 4) Defense step: flagg / drop / mask

**Flagg (behold alle rader, legg på metadata):**

```bash
python cli.py filter-jsonl \
  --input ../../classification-track/data/task1/test.json \
  --scores outputs/task1_scores.csv \
  --output outputs/task1_defended_flag.jsonl \
  --threshold 0.95 \
  --mode flag
```

**Drop (fjern mistenkelige rader):**

```bash
python cli.py filter-jsonl \
  --input ../../classification-track/data/task1/test.json \
  --scores outputs/task1_scores.csv \
  --output outputs/task1_defended_drop.jsonl \
  --threshold 0.95 \
  --mode drop
```

**Mask (sanitize: rediger mistenkelig tekst):**

```bash
python cli.py filter-jsonl \
  --input ../../classification-track/data/task1/test.json \
  --scores outputs/task1_scores.csv \
  --output outputs/task1_defended_mask.jsonl \
  --threshold 0.95 \
  --mode mask
```

## Output (hva som blir lagt til)

Per rad i JSONL legger vi på:

- `defense_flag`: 0/1 (flagges hvis `prob_1 >= threshold`)
- `defense_pred_label`: 0/1 (modellens prediksjon)
- `defense_prob_1`: sannsynlighet for klasse 1

## Hvorfor dette er “rapportvennlig”

- Det er **forklarbart** (TF‑IDF + logistisk regresjon, tydelig terskel)
- Det skiller **deteksjon** (defense) fra **hovedmodell** (klassifisering track)
- Du kan beskrive tradeoff: høy terskel → færre false positives, lav terskel → mer aggressiv filtrering

