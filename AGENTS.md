# AGENTS.md — Irreducible Rules (`kaggle`)

1. **Canonical spec**: [KAGGLE_DISCOVERY_LOG.md](KAGGLE_DISCOVERY_LOG.md) is the single source of truth; `kaggle_reliability.csv` is the append-only sampling ledger. Update both together; README is only an index.
2. **No Secrets Ever**: No tokens, `kaggle.json`, API keys, or emails in files, argv, logs, or commits.
3. **Hard Repo Boundary**: Zero files changed in `fantastic25hippo/colab`; official Kaggle Jupyter REST + WS only — never port `colrun`/SSH/tunnel/clicker patterns (ToS guard in log §4.3).
4. **Evidence Labels Only**: Tag quantitative claims `MEASURED`, `DOCUMENTED`, `ESTIMATE`, `DERIVED`, or `GAP`.
5. **Model-Agnostic Configs & Promotion Gates**: Keep all models, engines, and hardware purely in `configs/` (zero hardcoded model IDs in Go/rules). Promoting a model to `status: "active"` requires passing live `T4 x2` `boot.json`/`gpu.json`/`workload.json` suite gates.
6. **Memory Store**: Persistent memory is OptMem store `kaggle` (`.optmem` → `store=kaggle`). Wake on turn 1; 1–3 dense notes per task; only the implementing session writes; subagents read-only.
7. **Verification Gate**: Before merge, run `gofmt -l .` (must be empty), `go vet ./...`, `go test -race -count=1 ./...`, `make lint-sh`, and `cmake -S t4x2-kaggle-engine -B t4x2-kaggle-engine/build -G Ninja -DT4X2_ENABLE_CUDA=OFF -DT4X2_WERROR=ON && cmake --build t4x2-kaggle-engine/build && ctest --test-dir t4x2-kaggle-engine/build --output-on-failure`; enable local pre-commit hooks with `git config core.hooksPath .githooks`.
