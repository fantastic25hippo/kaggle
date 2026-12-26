# kaggle

Model-agnostic `T4 x2` inference control plane and measurements for Kaggle as a companion to the Colab repo.

- [KAGGLE_DISCOVERY_LOG.md](KAGGLE_DISCOVERY_LOG.md) — canonical spec, measured results, and gates
- [configs/](configs/) — pure-data v2 configs (`defaults`, `hardware/`, `engines/`, `suites/`, `models/`)
- [cmd/kgrun/](cmd/kgrun/) — Go stdlib control plane (`kgrun`)
- [2026-12-24-discovery.md](2026-12-24-discovery.md) — Phase 0 (`0a`–`0d`) & official Kaggle Jupyter Server `MEASURED` results
- [kaggle_reliability.csv](kaggle_reliability.csv) — append-only reliability sampling ledger
- [docs/pi-t3-workflow.md](docs/pi-t3-workflow.md) — opt-in Pi & T3 Code `kgrun` workflow
- [AGENTS.md](AGENTS.md) — rules for agents; memory in OptMem store `kaggle` (`.optmem`)
