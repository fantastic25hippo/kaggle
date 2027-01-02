# kaggle

Model-agnostic `T4 x2` inference control plane and measurements for Kaggle (companion to Colab).

Docs: [KAGGLE_DISCOVERY_LOG.md](KAGGLE_DISCOVERY_LOG.md) · [AGENTS.md](AGENTS.md) · [2026-12-24-discovery.md](2026-12-24-discovery.md) · [GRIEVANCES.md](GRIEVANCES.md) · [kaggle_reliability.csv](kaggle_reliability.csv) · [docs/t4x2-hardware.md](docs/t4x2-hardware.md) · [t4x2-kaggle-engine/DESIGN.md](t4x2-kaggle-engine/DESIGN.md) · [t4x2-kaggle-engine/IMPOSSIBLE.md](t4x2-kaggle-engine/IMPOSSIBLE.md)

Packages: cmd/kgrun · cmd/kgrun-vm · internal/build · internal/collect · internal/config · internal/httpbody · internal/jws · internal/keepalive · internal/plan · internal/probe · internal/proxy · internal/qualify · internal/secreturl · internal/shellquote · internal/supervisor (pure-data configs in [configs/](configs/)).

## Prerequisites

- **Go 1.22+** (stdlib-only, zero external module dependencies).
- **Clipboard CLI (optional)**: `pbpaste`/`pbcopy` (macOS) or `xclip`/`xsel`/`wl-clipboard` (Linux) for `--from-clipboard` and `save-url`; without one, pipe the URL to `kgrun save-url` or `kgrun up --read-stdin`.

## Quickstart

1. **Install & verify**: `make install` (builds `kgrun` and `kgrun-vm` into `$(PREFIX)/bin`, default `~/.local/bin`), then `kgrun version` and `kgrun help`.
2. **Inspect models & defaults**: `kgrun models list` (built-in defaults for model, engine, hardware, and suite live in [configs/defaults.json](configs/defaults.json), so `--model` and `--ctx` are optional).
3. **Start a session & sync Pi/T3**: copy your Kaggle Jupyter proxy URL and run `kgrun up --from-clipboard --install-pi` (or pipe via `kgrun save-url` / `kgrun up --read-stdin`; override with `--model <id> --ctx <n>`, aliases `--context-length` / `--agent-dir`).

## Config discovery, Pi/T3 & OpenCode AGENTS sync

- **Configs**: resolved via `--configs-dir`, `$KGRUN_CONFIGS_DIR`, upward search for `configs/defaults.json` (cwd + binary metadata), then relative `configs`.
- **Pi/T3 provider**: `make install-pi-provider` or `kgrun models sync-pi` merges the opt-in provider into `${PI_CODING_AGENT_DIR:-~/.pi/agent}/models.json` and read-only `${T3_SETTINGS_FILE:-~/.t3/userdata/settings.json}` Pi profiles (`.bak.<UTC>` backup only on change; flags: `--models-file`/`$PI_MODELS_FILE`, `--pi-dir`/`--agent-dir`, `--model`, `--ctx`/`--context-length`, `--max-tokens`, `--kv-type f16`, `--include-archived`, `--configs-dir`, `--dry-run`, `--print-only`; `kgrun models export-pi` prints JSON).
- **OpenCode AGENTS rule (opt-in)**: `kgrun agents sync` idempotently merges the `<!-- kgrun-kaggle-rule:start -->` … `<!-- kgrun-kaggle-rule:end -->` block into `${XDG_CONFIG_HOME:-~/.config}/opencode/AGENTS.md` while preserving all surrounding text (creates `.bak.<UTC>` only on modification; flags: `--file <path>`, `--dry-run`, `--print-only`).
