# Submission code (required in test phase)

Denne mappa inneholder **defense-implementasjonen** som brukes for å reprodusere resultatene i `submission/*.csv` i test phase.

## Struktur

```
submission/code/
├── classification-track/
│   ├── README.md
│   ├── pred.sh
│   ├── baseline_wag.sh
│   └── scripts/
│       ├── predict.py
│       └── baseline_wag.py
│   └── tfidf-trigger-detector/
│       ├── cli.py
│       └── README.md
└── README.md
```

## Reproducibility (kort)

Se `submission/code/classification-track/README.md` for kommandoer som:

- installerer dependencies
- laster ned test assets (`python download_resources.py`)
- kjører defense pipeline (TF‑IDF trigger detector)
- genererer artifacts/outputs (scores, flagged JSONL, plot)

> Merk: Starter kit sin `create_submission.sh` zip’er **alt i `submission/`**.  
> Når `submission/code/` finnes, blir den automatisk inkludert i `submission.zip`.

