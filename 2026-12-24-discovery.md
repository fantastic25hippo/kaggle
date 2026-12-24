# Phase 0 Discovery & Official Kaggle Jupyter Server Results (2026-12-24)

**Status:** `MEASURED` — Phase 0 **4/4 PASS** (`0a`–`0d`) in an isolated non-Q1 `T4 x2` session.  
**Scope:** Verification of the official Kaggle Jupyter Server endpoint and `kgrun` runtime assumptions. No JWE URLs, tokens, or secrets are recorded here.  
**Canonical spec:** [KAGGLE_DISCOVERY_LOG.md](KAGGLE_DISCOVERY_LOG.md)

---

## Official Kaggle Jupyter Server

- **Surface:** `Run > Kaggle Jupyter Server` (`VSCode Compatible URL`)
- **Auth & Headers (`MEASURED`):** Path-embedded JWE bearer auth. Requires `User-Agent: Mozilla/5.0` (custom `User-Agent` returns `404`).
- **Live Endpoints (`MEASURED`):**
  - `GET /api/kernels` → `HTTP 200`
  - `GET /api/terminals` → `HTTP 200`
  - `WS /api/kernels/<id>/channels` → `HTTP 101`
  - `/proxy/8080/` → `GET` `HTTP 200`, `POST /v1/chat/completions` `HTTP 200`, zero XSRF `403`

---

## 0c — Scratch Mount (`PASS`)

- **Measured layout (`MEASURED`):**
  - `/tmp` sits on root `overlay` (`57.6 GiB` container scratch)
  - `/dev/shm` is separate (`14G tmpfs`)
  - `/kaggle/working` is separate (`19.5 GiB`)
- **Decision:** Pin `/tmp/kgrun` in `kaggle/bootstrap.sh`.

---

## 0a — Wire SSE & Timeout (`PASS -> Path B`, Kill Criterion #3 cleared)

- **Streaming SSE test (`MEASURED`):** Real `HTTP/1.1` chunked SSE with `Accept-Encoding: identity` and `X-Accel-Buffering: no` is buffered by Kaggle's proxy — all 6 chunks arrived within `6 ms` at EOF.
- **Long request timeout test (`MEASURED`):** Non-streaming 70s `POST /proxy/8080/slow` returned `HTTP 200` in `70.53s`.
- **Decision:** `kgrun` uses **Path B** (upstream `stream: false`, local SSE `: keep-alive` comments, synthetic OpenAI SSE delta chunks + `[DONE]`).

---

## 0d — Idle-Timer Soak (`PASS -> REST-only`, Kill Criterion #2 cleared)

- **Keep-alive soak (`MEASURED`):** `23/23` unattended `GET /api/kernels` pings (60s interval, `14:33:17`–`14:56:37 IST`) returned `HTTP 200`.
- **Post-soak inference (`MEASURED`):** Post-23m `POST /proxy/8080/v1/chat/completions` returned `HTTP 200` (`3.88s`).
- **Decision:** `kgrun` uses REST-only keep-alive → **100% Go stdlib, zero external dependencies**.

---

## 0b — Binary & Mellum2.1 Parity (`PASS`)

- **Engine (`MEASURED`):**
  - Source: `avgrocketman/colab-compile-cache` `@165e20b760de22163de47254fe7f63515e57f23e`
  - Artifact: `cpp/llamacpp/7de1119f/t4-sm_75-cu130/llama-server-t4-sm_75-cu130-7de1119f.tar.gz` (`66,050,013 B`, `sha256: 83d7c9d3e5573cdd4f9f95fb008a881c49b95aa0fa4741fc21f40d68a8850867`)
  - Runtime compatibility: Zero missing shared libs (`ldd`) on Kaggle `Ubuntu GLIBC 2.39` (binary max `GLIBC_2.38`); reported version `1.1.1-dev (build 1, commit 7de1119)`.
- **Model (`MEASURED`):**
  - Source: `avgrocketman/Mellum2.1-12B-A2.5B-Thinking-GGUF` `@c5575f4ff6969b858a1c1c80b78a32c987aa99d9`
  - Artifact: `Mellum2.1-12B-A2.5B-Thinking-Q4_K_M.gguf` (`8,071,295,264 B`, `sha256: ecc4d5b8107fc219e23c494b2d107552137637b6c6002ee713e0ba8af7fa2755`)
- **Download & serving verification (`MEASURED`):**
  - Pure `curl` + FIFO streaming `sha256` to `/tmp/kgrun/models/mellum.gguf` completed in `63s` (~122 MiB/s, zero Python, exact `sha256` match).
  - `CUDA_VISIBLE_DEVICES=0` `llama-server --jinja` healthy in `5s`.
  - Structured `reasoning_content` + `tool_calls` verified.
  - Throughput: `95.76 tok/s` decode (`506.46 tok/s` prompt eval).

---

## Gate Status

- **Decision gate:** Pi/T3 default wiring remains gated behind `Q1` GO (kill date Sat `2026-12-26 05:30 IST`).
