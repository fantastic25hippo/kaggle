# kaggle

Model-agnostic `T4 x2` inference control plane and measurements for Kaggle (companion to Colab).

Docs: [KAGGLE_DISCOVERY_LOG.md](KAGGLE_DISCOVERY_LOG.md) · [AGENTS.md](AGENTS.md) · [2026-12-24-discovery.md](2026-12-24-discovery.md) · [kaggle_reliability.csv](kaggle_reliability.csv) · [docs/pi-t3-workflow.md](docs/pi-t3-workflow.md) · [docs/t4x2-hardware.md](docs/t4x2-hardware.md)

## Repo Map

| Path | Role |
| --- | --- |
| [cmd/kgrun/](cmd/kgrun/) | Go stdlib CLI control plane (`up`, `stop`, `serve`, `verify`, `save-url`, run logs) |
| [configs/](configs/) | Pure-data v2 configs (`defaults.json`, `hardware/`, `engines/`, `suites/`, `models/`) |
| [internal/collect/](internal/collect/) | Host, cgroup, `nvidia-smi`, `dmon`, `ctypes` P2P, and `boot.json`/`gpu.json` collectors |
| [internal/config/](internal/config/) | v2 config loader, strict validation, ToS/arch checks, and Pi provider export |
| [internal/jws/](internal/jws/) | Kaggle Jupyter REST + WebSocket execution client |
| [internal/keepalive/](internal/keepalive/) | Background session keepalive loop |
| [internal/plan/](internal/plan/) | Deterministic `RunPlan` compiler and `plan_sha256` hashing |
| [internal/probe/](internal/probe/) | Remote endpoint health and boot-state probes |
| [internal/proxy/](internal/proxy/) | Loopback OpenAI-compatible HTTP proxy with SSE keepalives |
| [internal/remoteboot/](internal/remoteboot/) | Remote bootstrap orchestration and health wait |
| [internal/secreturl/](internal/secreturl/) | Secret URL parsing, redaction, stdin/runtime-file IO, loopback guard |
| [internal/supervisor/](internal/supervisor/) | Remote staging (`supervisor.sh`), plan-hash reuse/start, and stderr tail fetch |
| [internal/verify/](internal/verify/) | Live suite gates (tool-call parity, soak, VRAM headroom, `nsys` summary) |
