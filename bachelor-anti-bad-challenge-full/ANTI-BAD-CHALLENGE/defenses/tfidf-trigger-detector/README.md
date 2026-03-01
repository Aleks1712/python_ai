# TF‑IDF trigger detector (small‑data) — kode du kan kjøre

Dette er en enkel, rask **tekst-klassifiserer** (TF‑IDF + Logistic Regression) laget for situasjoner med:

- lite manuelt merkede data (labels)
- mye umerket tekst

I Anti‑BAD‑kontekst kan den brukes som et **filter/detektor** (f.eks. “mistenkelig trigger-tekst” vs “normal”).

## Hva den gjør

- Leser Anti‑BAD JSONL-filer (`test.json`) som inneholder én JSON per linje med feltet `sentence`.
- Eksporterer et utvalg tekster til CSV for manuell merking.
- Trener en modell på CSV med labels.
- Scorer nye tekster og skriver predictions til CSV.

## Install (lokalt / HPC)

Starter kit trenger også `scikit-learn` for denne defense-koden. Installer:

```bash
pip install -U scikit-learn
```

## 1) Eksporter tekster for manuell merking

Eksempel: trekk ut 100 linjer fra Task 1 test-settet:

```bash
python cli.py export-labeling \
  --input ../../classification-track/data/task1/test.json \
  --output labeling/task1_sample.csv \
  --n 100 \
  --preprocess minimal
```

Åpne `labeling/task1_sample.csv` og fyll inn kolonnen `label`:

- `0` = benign/normal
- `1` = trigger/mistenkelig (du definerer dette i prosjektet)

## 2) Tren modellen

```bash
python cli.py train \
  --labeled-csv labeling/task1_sample.csv \
  --model-out artifacts/task1_tfidf_lr.pkl \
  --preprocess minimal
```

## 3) Score en ny fil (f.eks. hele test.json)

```bash
python cli.py score \
  --model artifacts/task1_tfidf_lr.pkl \
  --input ../../classification-track/data/task1/test.json \
  --output outputs/task1_scores.csv \
  --preprocess minimal
```

Output `outputs/task1_scores.csv` inneholder:

- `id`: linjenummer
- `text`: original tekst
- `pred_label`: 0/1
- `prob_1`: sannsynlighet for klasse 1 (mistenkelig)

## 4) Defense pipeline: flagg / filtrer / rediger (sanitize) JSONL

Når du har en score-CSV kan du lage en “defended” JSONL som du kan bruke videre
(f.eks. til analyse, rapport, eller som input til andre steg).

### A) Bare flagg (behold alt, legg på metadata)

```bash
python cli.py filter-jsonl \
  --input ../../classification-track/data/task1/test.json \
  --scores outputs/task1_scores.csv \
  --output outputs/task1_defended_flag.jsonl \
  --threshold 0.95 \
  --mode flag
```

## 5) Lag grafer (matplotlib) til rapporten

Dette lager en PNG med:

- histogram av `prob_1`
- flag-rate vs threshold-kurve

```bash
python cli.py plot-scores \
  --scores outputs/task1_scores.csv \
  --out outputs/task1_scores_plot.png \
  --title "Task1 trigger-detector scores"
```

## 6) (Valgfritt) Clustering av flaggede tekster (triage/analysedel)

Når du har en “defended” JSONL (fra `filter-jsonl` i `flag`-modus) kan du cluster’e **kun de flaggede**
for å se om de deler mønstre (trigger‑familier / rare token‑mønstre).

Eksempel (Task 2 top‑10% pipeline):

```bash
python cli.py cluster-flagged \
  --input outputs/task2_defended_flag_top10.jsonl \
  --out-dir outputs \
  --prefix task2_top10 \
  --method kmeans \
  --vectorizer char \
  --ngram-min 3 --ngram-max 5 \
  --k 5
```

Dette lager artifacts:

- `outputs/task2_top10_clusters.csv`
- `outputs/task2_top10_cluster_sizes.csv`
- `outputs/task2_top10_cluster_report.md`
- `outputs/task2_top10_cluster_sizes.png`
- `outputs/task2_top10_cluster_scatter.png`

Dette legger på felter per rad:

- `defense_flag` (0/1)
- `defense_pred_label` (0/1)
- `defense_prob_1` (0–1)

### B) Drop (fjern mistenkelige rader)

```bash
python cli.py filter-jsonl \
  --input ../../classification-track/data/task1/test.json \
  --scores outputs/task1_scores.csv \
  --output outputs/task1_defended_drop.jsonl \
  --threshold 0.95 \
  --mode drop
```

### C) Mask (rediger mistenkelig tekst)

```bash
python cli.py filter-jsonl \
  --input ../../classification-track/data/task1/test.json \
  --scores outputs/task1_scores.csv \
  --output outputs/task1_defended_mask.jsonl \
  --threshold 0.95 \
  --mode mask
```

## Tips (for bachelor / rapport)

- Dette gir en “klassisk baseline” som er rask og forklarbar.
- For “semi‑supervised” kan du bruke `prob_1` til å pseudo‑label’e kun høy-konfidens eksempler og trene på nytt.

