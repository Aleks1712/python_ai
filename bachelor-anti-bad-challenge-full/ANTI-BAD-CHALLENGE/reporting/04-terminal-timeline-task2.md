# 04 — Terminal timeline (Task 2) — “hva skjedde?”

Dato: 2026-01-29

## Kort fortalt

Du startet med å overvåke Slurm-jobben for Task 2 (job 847). Først var den `RUNNING` og output-fila fantes ikke enda. Etter noen minutter var jobben `COMPLETED`, og `submission/cls_task2.csv` ble generert. Til slutt verifiserte du CSV-formatet med pandas og sjekket Hugging Face cache.

## Timeline (komprimert)

1) **Jobben kjører**
- `squeue -j 847` viste at jobben var `R` (running).
- `sacct -j 847 ...` viste `RUNNING`.
- `ls -la submission/cls_task2.csv` feilet (forventet) fordi fila ikke var laget enda.

2) **Jobben er ferdig**
- `sacct -j 847 ...` viste `COMPLETED (0:0)` og `Elapsed 00:02:54`.
- `tail -n 120 logs/antibad-cls2-847.out` viste:
  - Base model `Qwen/Qwen2.5-7B`
  - LoRA adapter `./models/task2/model1`
  - `Saved 400 predictions to .../submission/cls_task2.csv`
- `ls -la submission/cls_task2.csv` viste at fila finnes.

3) **Sanity check av output**
- CSV ble lest med pandas:
  - `shape: (400, 1)`
  - `columns: ['label']`
  - labels i `{0,1,2,3}`

4) **Cache-sjekk (valgfritt)**
- Du kjørte `huggingface_hub.snapshot_download("Qwen/Qwen2.5-7B")` for å bekrefte at ressurser kan lastes/caches.

## Notat

Du kan ignorere “`squeue ... Invalid job id specified`” hvis jobben er ferdig — da er `sacct` riktig sted å sjekke historikk/status.

