# kaggle

Model-agnostic `T4 x2` inference control plane and measurements for Kaggle (companion to Colab).

Docs: [KAGGLE_DISCOVERY_LOG.md](KAGGLE_DISCOVERY_LOG.md) · [AGENTS.md](AGENTS.md) · [2026-12-24-discovery.md](2026-12-24-discovery.md) · [kaggle_reliability.csv](kaggle_reliability.csv) · [docs/t4x2-hardware.md](docs/t4x2-hardware.md)

## Install

```sh
make install              # builds kgrun into $(PREFIX)/bin (default ~/.local/bin)
make install-pi-provider  # builds kgrun, then runs `kgrun models sync-pi`
```

`kgrun models sync-pi` merges the opt-in provider exported from
[configs/](configs/) into Pi's `models.json` without changing Pi defaults.
By default it updates `~/.pi/agent/models.json` plus every Pi profile
(`PI_CODING_AGENT_DIR/models.json`) referenced by the T3 settings file
(read-only; `${T3_SETTINGS_FILE:-~/.t3/userdata/settings.json}`), preserving
all other providers and keys and writing a `models.json.bak.<UTC>` backup
only when a file actually changes (repeat runs are no-ops). Useful flags:
`--models-file <path>` / `$PI_MODELS_FILE` (single explicit target; disables
T3 profile auto-registration), `--pi-dir <dir>`, `--model <id>`,
`--ctx <n>`, `--max-tokens <n>`, `--kv-type f16`, `--include-archived`,
`--configs-dir <dir>`, `--dry-run`, and `--print-only`.
`kgrun models export-pi` still prints the provider JSON to stdout.

## Kaggle GPU AGENTS rule (opt-in, manual)

There is no installer script for the OpenCode/T3 Code AGENTS rule. To opt
in, paste the sentinel-fenced block below into
`${XDG_CONFIG_HOME:-~/.config}/opencode/AGENTS.md` (between
`<!-- kgrun-kaggle-rule:start -->` and `<!-- kgrun-kaggle-rule:end -->`):

> Trigger only on a pasted Kaggle Jupyter proxy URL, "Kaggle GPU is up", or
> an explicit `kaggle/<model-id>` request; never change default models or
> providers, and never put Kaggle URLs/tokens in argv, files, logs, or
> commits. Sync Pi first (`make install-pi-provider` or
> `kgrun models sync-pi --model <model-id> --ctx <n_ctx>`), then boot with
> `kgrun up --from-clipboard --model <model-id>` and refresh T3 discovery.
> All hardware/engine/model parameters come from `configs/`; never hardcode
> model IDs, split modes, or context sizes.
