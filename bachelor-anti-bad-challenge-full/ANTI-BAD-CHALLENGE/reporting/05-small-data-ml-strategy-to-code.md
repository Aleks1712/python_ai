# 05 — Fra “small‑data ML strategi” til kode (hva vi implementerte)

Dato: 2026-01-29

## Mål

Gjøre “small labelled + mye unlabelled” om til noe dere faktisk kan kjøre:

- eksportere samples til manuell merking
- trene en rask baseline (TF‑IDF + Logistic Regression)
- score/flagge nye tekster med sannsynlighet (confidence) for klasse 1

## Implementert kode

Mappe:

- `defenses/tfidf-trigger-detector/`

Inneholder:

- `cli.py`: eksport → trening → scoring
- `labeling/`: (CSV du merker manuelt)
- `artifacts/`: lagrede modeller (ignores av git)
- `outputs/`: score-resultater (ignores av git)

## Hvorfor dette er nyttig i bachelorprosjektet

Når dere har få labels kan dere:

- starte med 50–200 manuelle labels
- bruke modellen til å score resten
- ta kun høy-konfidens samples (pseudo‑labels) eller de mest usikre (active learning)

Det gir en konkret “pipeline” som er lett å forklare i metodekapittelet, mens du som koder leverer faktisk kjørbar kode.

