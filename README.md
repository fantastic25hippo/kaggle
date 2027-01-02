# kaggle

Model-agnostic `T4 x2` inference control plane and measurements for Kaggle (companion to Colab).

Docs: [KAGGLE_DISCOVERY_LOG.md](KAGGLE_DISCOVERY_LOG.md) · [AGENTS.md](AGENTS.md) · [2026-12-24-discovery.md](2026-12-24-discovery.md) · [GRIEVANCES.md](GRIEVANCES.md) · [kaggle_reliability.csv](kaggle_reliability.csv) · [docs/t4x2-hardware.md](docs/t4x2-hardware.md) · [t4x2-kaggle-engine/DESIGN.md](t4x2-kaggle-engine/DESIGN.md) · [t4x2-kaggle-engine/IMPOSSIBLE.md](t4x2-kaggle-engine/IMPOSSIBLE.md)

Packages: cmd/kgrun · cmd/kgrun-vm · internal/build · internal/collect · internal/config · internal/httpbody · internal/jws · internal/keepalive · internal/plan · internal/preflight · internal/probe · internal/proxy · internal/qualify · internal/secreturl · internal/shellquote · internal/supervisor (pure-data model/engine/hardware configs in [configs/](configs/)).

## Install & sync Pi

`make install` builds `kgrun` into `$(PREFIX)/bin` (default `~/.local/bin`) with embedded config-root discovery metadata; `make install-pi-provider` builds it and runs `kgrun models sync-pi`.

All config-reading commands (`check`, `up`, `verify`, `build`, `qualify`, `models list`, `models export-pi`, `models sync-pi`) resolve the configs directory via `--configs-dir`, then `$KGRUN_CONFIGS_DIR`, then an upward search for `configs/defaults.json` from the working directory and binary install metadata, and finally relative `configs`.

One-step bring-up and Pi/T3 registration from any directory: `kgrun up --from-clipboard --model <id> --ctx <n> --install-pi` (aliases: `--context-length` for `--ctx`, `--agent-dir` for `--pi-dir`).

`kgrun models sync-pi` (and `kgrun up --install-pi`) merges the opt-in provider exported from [configs/](configs/) into Pi's `models.json` without changing Pi defaults: by default `${PI_CODING_AGENT_DIR:-~/.pi/agent}/models.json` plus every Pi profile (`PI_CODING_AGENT_DIR/models.json`) referenced by the read-only T3 settings file (`${T3_SETTINGS_FILE:-~/.t3/userdata/settings.json}`), preserving all other providers/keys, with a `models.json.bak.<UTC>` backup only when a file changes (repeat runs are no-ops). Flags: `--models-file <path>`/`$PI_MODELS_FILE` (single explicit target, disables T3 auto-registration), `--pi-dir`/`--agent-dir <dir>`, `--model <id>`, `--ctx`/`--context-length <n>`, `--max-tokens <n>`, `--kv-type f16`, `--include-archived`, `--configs-dir <dir>`, `--dry-run`, `--print-only`. `kgrun models export-pi` prints the provider JSON to stdout.

## Kaggle GPU AGENTS rule (opt-in, manual)

No installer script: paste the sentinel-fenced block (`<!-- kgrun-kaggle-rule:start -->` … `<!-- kgrun-kaggle-rule:end -->`) into `${XDG_CONFIG_HOME:-~/.config}/opencode/AGENTS.md`:

> Trigger only on a pasted Kaggle Jupyter proxy URL, "Kaggle GPU is up", or an explicit `kaggle/<model-id>` request; never change default models/providers, and never put Kaggle URLs/tokens in argv, files, logs, or commits.
> Boot and sync Pi/T3 in one step with `kgrun up --from-clipboard --model <id> --ctx <n> --install-pi` (or run `kgrun models sync-pi` separately) and refresh T3 discovery. All hardware/engine/model parameters come from [configs/](configs/); never hardcode model IDs, split modes, or context sizes.
