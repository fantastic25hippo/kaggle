# kaggle

Model-agnostic `T4 x2` inference control plane and measurements for Kaggle (companion to Colab).

Docs: [KAGGLE_DISCOVERY_LOG.md](KAGGLE_DISCOVERY_LOG.md) · [AGENTS.md](AGENTS.md) · [2026-12-24-discovery.md](2026-12-24-discovery.md) · [GRIEVANCES.md](GRIEVANCES.md) · [kaggle_reliability.csv](kaggle_reliability.csv) · [docs/t4x2-hardware.md](docs/t4x2-hardware.md) · [t4x2-kaggle-engine/DESIGN.md](t4x2-kaggle-engine/DESIGN.md) · [t4x2-kaggle-engine/IMPOSSIBLE.md](t4x2-kaggle-engine/IMPOSSIBLE.md)

Packages: cmd/kgrun · cmd/kgrun-vm · internal/build · internal/collect · internal/config · internal/httpbody · internal/jws · internal/keepalive · internal/plan · internal/probe · internal/proxy · internal/qualify · internal/secreturl · internal/shellquote · internal/supervisor (pure-data model/engine/hardware configs in [configs/](configs/)).

## Install & sync Pi

`make install` builds `kgrun` into `$(PREFIX)/bin` (default `~/.local/bin`); `make install-pi-provider` builds it and runs `kgrun models sync-pi`.

`kgrun models sync-pi` merges the opt-in provider exported from [configs/](configs/) into Pi's `models.json` without changing Pi defaults: by default `~/.pi/agent/models.json` plus every Pi profile (`PI_CODING_AGENT_DIR/models.json`) referenced by the read-only T3 settings file (`${T3_SETTINGS_FILE:-~/.t3/userdata/settings.json}`), preserving all other providers/keys, with a `models.json.bak.<UTC>` backup only when a file changes (repeat runs are no-ops). Flags: `--models-file <path>`/`$PI_MODELS_FILE` (single explicit target, disables T3 auto-registration), `--pi-dir <dir>`, `--model <id>`, `--ctx <n>`, `--max-tokens <n>`, `--kv-type f16`, `--include-archived`, `--configs-dir <dir>`, `--dry-run`, `--print-only`. `kgrun models export-pi` prints the provider JSON to stdout.

## Kaggle GPU AGENTS rule (opt-in, manual)

No installer script: paste the sentinel-fenced block (`<!-- kgrun-kaggle-rule:start -->` … `<!-- kgrun-kaggle-rule:end -->`) into `${XDG_CONFIG_HOME:-~/.config}/opencode/AGENTS.md`:

> Trigger only on a pasted Kaggle Jupyter proxy URL, "Kaggle GPU is up", or an explicit `kaggle/<model-id>` request; never change default models/providers, and never put Kaggle URLs/tokens in argv, files, logs, or commits.
> Sync Pi first (`make install-pi-provider` or `kgrun models sync-pi --model <id> --ctx <n>`), then boot with `kgrun up --from-clipboard --model <id>` and refresh T3 discovery. All hardware/engine/model parameters come from [configs/](configs/); never hardcode model IDs, split modes, or context sizes.
