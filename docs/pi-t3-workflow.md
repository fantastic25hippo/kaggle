# Pi & T3 Code Workflow (`kgrun` Kaggle Provider)

Opt-in companion workflow for routing Pi subagent turns to a Kaggle `T4 x2` notebook through the local loopback proxy `kgrun`.

> **Pre-Q1 Status (`DOCUMENTED`)**: The `kaggle` provider is strictly opt-in and non-default (`settings.json` and default provider/model settings are never modified). Pi/T3 default wiring and live automation remain gated behind `Q1 = GO` (kill date Sat `2026-12-26 05:30 IST`).

## One-Time Setup

```bash
make install && make install-pi-provider
```

- `make install` builds `kgrun` into `${PREFIX:-$HOME/.local}/bin/kgrun`.
- `make install-pi-provider` runs `./scripts/install-pi-provider.sh` (zero Python, zero `jq`; uses `node`) to merge the opt-in `providers.kaggle` entry into `${PI_CODING_AGENT_DIR:-$HOME/.pi/agent}/models.json`, creating a `.bak.<UTC>` backup when updating an existing file.
- Use `--models-file <path>` or `PI_MODELS_FILE` to target a non-default `models.json`.

## 3-Step Manual Workflow

1. **Kaggle `T4 x2` notebook cell** — run the bootstrap script, then copy the notebook's `VSCode Compatible URL` as a secret (do not paste it into chat, logs, or files):
   ```bash
   !curl -fsSL https://raw.githubusercontent.com/fantastic25hippo/kaggle/main/kaggle/bootstrap.sh | bash
   ```
2. **Laptop** — start the loopback proxy (binds `127.0.0.1:18080`, reads the URL securely via stdin/TTY):
   ```bash
   kgrun serve
   ```
3. **T3 Code** — tell your agent `"Kaggle GPU is up"`. Never paste the Kaggle URL into T3 Code.

## T3 Code Agent Instruction Snippet

Copy and paste this instruction block into T3 Code:

```text
When I say "Kaggle GPU is up", use the opt-in local Kaggle provider via Pi:
1. Check health first: curl -fsS --max-time 3 http://127.0.0.1:18080/health
   Never ask for, read, log, or inspect the Kaggle JWE URL.
2. Dispatch a Pi subagent:
   pi --provider kaggle --model mellum --no-session -p "<task>"
   (or interactive: pi --provider kaggle --model mellum)
3. Error handling:
   - Connection refused: kgrun serve is not running on 127.0.0.1:18080. Tell me to run `kgrun serve`.
   - HTTP 503 with `kaggle_session_expired`: the Kaggle session expired (~40-min idle cutoff). Tell me to restart the Kaggle notebook cell and `kgrun serve`.
```

### Session Expiry & Keep-Alive Notes

- Idle cutoff: ~40 min (`MEASURED`).
- `GET /api/kernels` polling does **not** reset the idle timer (`MEASURED`).
- Jupyter WebSocket `execute_request` keep-alive remains unverified (`GAP`).

## Verified Live E2E Benchmark (`MEASURED`, 2026-12-24 15:57 IST)

| Metric / Check | Value | Label |
| --- | --- | --- |
| Decode throughput | `97.68 tok/s` | `MEASURED` |
| Prompt eval throughput | `433.86 tok/s` | `MEASURED` |
| `reasoning_content` | Valid | `MEASURED` |
| `tool_calls` | Present with `index: 0` | `MEASURED` |
| `finish_reason` | `"tool_calls"` | `MEASURED` |
| `usage` | Present | `MEASURED` |
| Stream terminator | `data: [DONE]` | `MEASURED` |
