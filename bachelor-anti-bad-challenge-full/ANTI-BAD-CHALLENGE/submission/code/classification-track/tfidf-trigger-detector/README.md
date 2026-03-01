# TF‑IDF trigger detector (defense code)

Dette er samme “small-data” defense-kode som brukes i prosjektet:

- export labeling CSV
- train TF‑IDF + Logistic Regression
- score JSONL
- flag/drop/mask JSONL (`filter-jsonl`)
- plot scores (PNG)

## Quick run (fra `ANTI-BAD-CHALLENGE/`)

```bash
source .venv/bin/activate
cd defenses/tfidf-trigger-detector

python cli.py export-labeling \
  --input ../../classification-track/data/task1/test.json \
  --output labeling/task1_sample.csv \
  --n 150 \
  --preprocess minimal

# fyll labeling/task1_sample.csv label-kolonnen (0/1) eller bruk autolabel i rapporten

python cli.py train \
  --labeled-csv labeling/task1_sample_AUTOLABELED.csv \
  --model-out artifacts/model_min.pkl \
  --preprocess minimal

python cli.py score \
  --model artifacts/model_min.pkl \
  --input ../../classification-track/data/task1/test.json \
  --output outputs/scores_min.csv \
  --preprocess minimal

python -m pip install -U matplotlib
python cli.py plot-scores \
  --scores outputs/scores_min.csv \
  --out outputs/scores_min.png \
  --title "Task1 scores (minimal)"

python cli.py filter-jsonl \
  --input ../../classification-track/data/task1/test.json \
  --scores outputs/scores_min.csv \
  --output outputs/task1_defended_flag_tau060.jsonl \
  --threshold 0.60 \
  --mode flag
```

## (Valgfritt) Clustering av flaggede tekster (triage/analysedel)

Hvis du vil analysere *hva slags* tekster som blir flagget, kan du cluster’e de flaggede radene:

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

Artifacts (lagres i `outputs/`):

- `task2_top10_clusters.csv`
- `task2_top10_cluster_report.md`
- `task2_top10_cluster_sizes.png`
- `task2_top10_cluster_scatter.png`

