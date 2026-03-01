# Reporting / logg for arbeidet

Denne mappa er ment som en **strukturert oppsummering** av alt vi gjør (én fil per aktivitet), slik at du enkelt kan bruke det direkte i rapport/innlevering.

## Struktur

- `00-index.md`: hurtig oversikt over status + lenker til detaljer
- `01-hpc-setup.md`: HPC/Slurm/venv-oppsett (kommandoer + hva som funket)
- `02-anti-bad-classification-task1.md`: status/resultat for Task 1
- `03-anti-bad-classification-task2.md`: status/resultat for Task 2
- `06-defense-pipeline.md`: defense pipeline (trigger-detektor → flagg/drop/mask)
- `07-defense-run-task1-autolabel.md`: kjørelogg + resultater (Task 1, autolabel)
- `08-defense-run-task2-autolabel.md`: kjørelogg (Task 2, autolabel)
- `trigger_proxy_test.py`: kjørbar proxy-test (trigger-injection → flip-rate + label-kollaps)
- `plot_trigger_proxy_results.py`: lager tabell (CSV/MD) + PNG-plots fra proxy-testen
- `99-checklist.md`: innsending / kvalitetssjekk (før du leverer)

## Regler (for ryddighet)

- Skriv dato øverst i hver fil.
- Legg inn:
  - **Mål** (hva du prøver å få til)
  - **Kommandoer** (nøyaktig hva du kjørte)
  - **Resultat** (output/filer + korte sanity checks)
  - **Feil og fiks** (hvis noe feilet)
  - **Neste steg**

> Viktig: Ikke legg inn passord, tokens eller API-nøkler her.

