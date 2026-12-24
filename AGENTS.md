# AGENTS.md — Irreducible Rules (`kaggle`)

1. **Canonical spec**: [KAGGLE_DISCOVERY_LOG.md](KAGGLE_DISCOVERY_LOG.md) is the single source of truth; `kaggle_reliability.csv` is the append-only sampling ledger. Update both together; README is only an index.
2. **No Secrets Ever**: No tokens, `kaggle.json`, API keys, or emails in files, argv, logs, or commits.
3. **Hard Repo Boundary**: Zero files changed in `fantastic25hippo/colab`; never port `colrun`/SSH/tunnel patterns to Kaggle (ToS guard in log §4.3).
4. **Evidence Labels Only**: Tag quantitative claims `MEASURED`, `DOCUMENTED`, `ESTIMATE`, `DERIVED`, or `GAP`.
5. **Decision Gate**: Hermetic `kgrun` tooling is authorized pre-Q1; Pi/T3 default wiring and live automation remain gated behind `Q1 = GO` (kill date Sat 2026-12-26 05:30 IST).
6. **Memory Store**: Persistent memory is OptMem store `kaggle` (`.optmem` → `store=kaggle`). Wake on turn 1; 1–3 dense notes per task; only the implementing session writes; subagents read-only.
