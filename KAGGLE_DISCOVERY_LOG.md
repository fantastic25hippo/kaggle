# Kaggle `T4 x2` & `TPU v5e-8` Discovery Log (`2026-12-23` – `2026-12-26`)

> **Status:** Preliminary baseline + Test 1/Test 3/Batch Control #1 + Phase 0 (`0a`–`0d`) + PRs `#10`–`#14` (`main @ 944e559`), Session 1 `G0 PASS`, locked `b13710` (`5090ef2`) T4 `sm_75` engine, live `nsys`/`dmon` profile, and PR 5 live `T4 x2` verification gate PASS + model promotion (`2026-12-26`, §9) complete (`0` Colab CU spent; `0` files touched in `fantastic25hippo/colab`).
> **Decision Gate:** 3-day reliability protocol active through **Sat 2026-12-26 05:30 IST** (`00:00 UTC` quota reset). Hermetic `kgrun` and the opt-in Pi `kaggle` provider are authorized pre-Q1; Pi/T3 default wiring and live automation remain gated behind `Q1 = GO`.

---

## 1. Account Quotas & Context
- **Background:** Previously abandoned headless `kaggle kernels push` due to 11+ hr `T4 x2` queues. On `2026-12-23 ~23:00 IST`, an interactive browser Draft Session (`GPU T4 x2`) assigned almost immediately and stayed up without preemption.
- **Quotas (ignoring Daily/Monthly AI Models):**
  - `Kaggle GPU`: **45 hrs/week** (`30` base + `15` Google AI Pro bonus)
  - `Kaggle TPU`: **20 hrs/week**
  - `Private Datasets`: **214.75 GB** (`1.05 MB` used)
  - `Private Models`: **214.75 GB** (`0 B` used — **429.5 GB** total private mountable storage)

---

## 2. Measured Kaggle `T4 x2` Hardware & Runtime Profile (`MEASURED`, 2026-12-23)

| Metric | Measured Value | Notes |
| --- | --- | --- |
| **GPUs** | `2 × Tesla T4` (`2 × 15 GiB` VRAM, `sm_75`) | CUDA `13.0`, driver `580.178.04`, `torch 2.11.0+cu130` |
| **Host CPU / RAM / Disk** | `4` vCPU, `31.346 GiB` RAM, `14.0 GiB` `/dev/shm` | `57.6 GiB` container disk, `19.502 GiB` `/kaggle/working`, `/tmp` write `0.22 GB/s` |
| **Memory & Interconnect** | GPU0 D2D **`240.71 GB/s`**, pinned H2D **`12.34 GB/s`** | `GPU0 <-> GPU1` topology **`PHB`**, `p2p_0_to_1: true`, **`9.89 GB/s`** uni & aggregate bidir (half-duplex shared PCIe bridge) |
| **One-Way `GPU0 -> GPU1` Handoff** | `16 MiB` = `1.73 ms`, `64 MiB` = `6.81 ms`, `256 MiB` = `27.18 ms` | `~0.2–2.7%` of a `~1.0 s` `S=8192` DiT step; coarse pipeline splits are effectively free |
| **FP16 `4096^3` GEMM & Thermal** | **`25.06 TFLOPS`** solo → **`42.01`** dual peak → **`41.95 TFLOPS`** sustained 15 s | Both GPUs steady at `67°C`, `1320`/`1215 MHz`, `0x4` 70 W SW cap; zero mutual throttling |
| **Video/DiT `sm_75` FP16 Roofline** | SDPA (`B=1, H=24, D=64`): `S=4096` `13.02 ms` (`7.91 TFLOPS`), `S=8192` `33.93 ms` (`12.15 TFLOPS`, `0.18 GiB`), `S=16384` `137.95 ms` (`11.96 TFLOPS`, `0.33 GiB`) | Zero NaN/Inf; 3D Conv VAE (`256->256, 16×64×64`): **`14.45 ms`** (`0.25 GiB`) |
| **Profilers & Runtime** | `nsys` OK (`rc=0`), CUPTI OK (`2` events), CUDA Graphs OK (`0.161 ms`), VMM OK (`true`) | **`ncu` BLOCKED (`ERR_NVGPUCTRPERM`, `rc=1`)** |

---

## 3. Preliminary Live Probe Results (`2026-12-23`, Interactive `T4 x2` Draft)

### 3.1 Network / Hugging Face Xet Pull
- Single-stream HF pull baseline: **`95.81 MB/s`**.
- Unauthenticated HF Xet pull (`5.14 GB` SDXL UNet fp16): **`335 MB/s`** wire download (`222 MB/s` reconstruction; **`173.39 MiB/s`** wall-clock over `28.24 s`).
- Remaining SDXL repo shards (`1.97 GB`): **`745 MB/s`** download, **`1.56 GB/s`** reconstruction.
- **Note:** `HF_HUB_ENABLE_HF_TRANSFER` is deprecated on Kaggle's `huggingface_hub`; use `HF_XET_HIGH_PERFORMANCE=1`.

### 3.2 Test 2 — Real `sm_75` Milestone 1 Check (`stabilityai/stable-diffusion-xl-base-1.0`, FP16, 20 steps)

| Check | Measured | Pre-Registered Gate | Verdict |
| --- | --- | --- | --- |
| **Solo 2-image baseline (`cuda:0`)** | `46.233 s` (`9.75 GiB` peak VRAM) | Baseline | — |
| **2× Independent Replicas (`cuda:0` + `cuda:1`)** | `21.395 s` wall (`21.395 s` / `20.650 s`), **`2.161×` speedup** | `>= 1.5×` speedup | **PASS** |
| **Bit-exact determinism (Solo vs. Replicas)** | `solo_0 == replica_0` (`d3972f40...`), `solo_1 == replica_1` (`84aa5ffc...`) | Identical SHA-256 | **PASS** |
| **Coarse Stage Split (`TE+VAE` on `cuda:1`, `UNet` on `cuda:0`)** | `23.512 s` total; handoff `0.319 ms + 0.284 ms = 0.603 ms` (**`0.003%`**) | `< 5%` transfer share | **PASS** |
| **Peak VRAM (max across all runs)** | **`10.104 GiB`** (`[10.104, 6.546]` split; `9.734` replicas) | `<= 13.5 GiB` / GPU | **PASS** |
| **Peak Host RAM (`VmHWM`)** | `7.057 GiB` parent; **`11.59 GiB`** combined (`2 × 5.795 GiB`) | `<= 26.0 GiB` | **PASS** |
| **Dtype & Numerical Audit** | All modules `torch.float16`, `has_bf16_params: false`, `output_finite_ok: true` | Zero silent BF16->FP32 | **PASS** |

- **Critical `sm_75` Gotcha:** `torch.cuda.is_bf16_supported()` returns **`true`** on `torch 2.11.0+cu130` even though Turing `sm_75` has **no native BF16 Tensor Cores**. Never gate dtype selection on `is_bf16_supported()` on T4; always force `dtype=torch.float16` explicitly.

---

## 4. Converged 5-Lens Plan (`A1..A5`, 3 Rounds, `5/5 PASS`)

### 4.1 3-Day Stratified Reliability Protocol (Kill Date: Sat 2026-12-26 05:30 IST)
- **Day 0 Zero-Compute Pre-Gates (5 min):**
  1. Confirm in Kaggle Account Settings whether **TPU v5e-8 identity verification** is complete and that Kaggle's `45 hr/wk` GPU pool does not deduct from Colab Pro's `200 CU/mo`.
  2. Confirm at least one Milestone 1/2 target model has an **existing runnable JAX/`torch_xla` path**. If either fails, mark `TPU v5e-8` as **`DEFERRED`**.
- **Sampling Matrix (Dec 24–26 IST, target `<= 1.5 hr` total GPU burn):**
  - **`T4 x2` Interactive Draft (`n = 9`):** 3 windows/day — Off-peak (`08:00 IST`), EU-peak (`15:00 IST`), US-peak (`23:00 IST`). Right-censor at **`300 s` (5 min)**.
  - **`T4 x2` Headless Control (`n = 3`):** 1 `Save & Run All` or `kaggle kernels push` per day in matched windows. Right-censor at **`900 s` (15 min)**.
  - **`TPU v5e-8` (`n = 3`, only if Day 0 passes):** 1/day + `> 100 GiB` BF16 HBM allocation check.
- **Pre-Registered Mutually Exclusive Gates (`T4 x2` Interactive, `n = 9`):**
  - **GO:** `>= 7/9` (`<= 2` censored at `300 s`), `p50 <= 60 s`, `p90 <= 180 s`, `0` mid-run preemptions on 30-min smoke runs.
  - **CONDITIONAL (manual/opportunistic only — zero tooling):** `5/9–6/9` assign within `300 s`, OR `>= 7/9` with `p50` `61–300 s` or `p90 > 180 s`.
  - **NO-GO (Hard Kill Date: Sat 2026-12-26 05:30 IST):** `< 5/9` assign within `300 s` OR recurring mid-run preemption → log `external-ceiling` in `IMPOSSIBLE.md`.
  - **TPU GO (if tested):** `>= 2/3` assign in `<= 180 s` AND `> 100 GiB` BF16 HBM allocation succeeds.

### 4.2 Deterministic Hardware Role Split

| Surface | Strictly Owns | Explicitly Banned |
| --- | --- | --- |
| **Colab Pro (`fantastic25hippo/colab` + `colrun`)** | `ncu` kernel profiling; automated SSH/REST/Pi loops; CPU/RAM/HF-ingress heavy work (`T4 High-RAM`: `8 vCPU` AVX-512, `50.99 GiB` RAM, `24.60 GiB` `/dev/shm`, `694.6 MiB/s` HF fetch) including verifying/quantizing and pushing weights once to Kaggle Private Models. | Burning `200 CU/mo` on embarrassingly-parallel batch renders once Kaggle passes `GO`. |
| **Kaggle `T4 x2` (`45 hr/wk`, `2×15 GiB`, `sm_75`)** *(if `GO`)* | **2× independent workers** (1 seed/shot per T4, zero PHB traffic, `41.95 TFLOPS` sustained FP16); **coarse stage/layer-split FP16/INT4/NF4 pipelines** (`<= 13.5 GiB`/GPU VRAM, `<= 26 GiB` host RAM, `< 5%` transfer overhead). | Tensor Parallelism / per-layer NCCL all-reduce; `ncu`; unquantized BF16/FP8 `22B–30B` weights; host-RAM loads `> 26 GiB`. |
| **Kaggle `TPU v5e-8` (`20 hr/wk`, `128 GiB` HBM)** *(if Day 0 + TPU `GO`)* | Unquantized BF16 `14B–30B` Milestone 2 models with a verified existing JAX/`torch_xla` path. | Custom CUDA diffusion pipelines or multi-week XLA porting spikes. |

### 4.3 Architecture & ToS-Safety Boundary
- **Hard Repo Boundary:** **`0` files changed in `fantastic25hippo/colab`.** Never port `colrun`, `setsid` daemons, or SSH/tunnel patterns into Kaggle.
- **Dead-Drop Artifact Contract (Only Bridge):**
  1. **Ingress:** Colab High-RAM pulls, SHA-256 verifies, quantizes/packs, and uploads once via `kagglehub`/Kaggle CLI to a Kaggle Private Model/Dataset (`429.5 GB` ceiling).
  2. **Execution:** Pure Kaggle notebook reading `/kaggle/input` and writing compact media + JSON receipts to `/kaggle/working` (`<= 19.5 GiB` cap).
  3. **Egress:** Local/Colab pulls outputs via official `kagglehub`/Kaggle CLI and verifies `sha256`.
- **Static ToS Guard:** Fail any Kaggle workflow containing `ngrok`, `frp`, `bore`, `cloudflared`, `tmate`, `localtunnel`, `ssh -R`, inbound HTTP servers, or browser-automation clickers.

---

## 5. Test 1 & Test 3 Results (`2026-12-24 00:30 IST`, `zainzulu/notebooka1c1cca70c` v1, headless `Save & Run All`, `GPU T4 x2`)

- **Private Model upload (datacenter-to-datacenter, `0` laptop bytes, `0` Colab CU):** `4897.3 MiB` (`5.14 GB`) SDXL FP16 UNet shard (`diffusion_pytorch_model.fp16.safetensors`) to `zainzulu/sdxl-unet-fp16-bench/pyTorch/v1` in **`52.12 s` (`94.0 MB/s`)**.
- **Headless Batch Control #1 (`1/3`, US-peak):** queued and assigned in **`~13 min` (`~780 s` < `900 s` cap)**; notebook execution completed cleanly in **`64.2 s`**.
- **Test 1 — Cold `/kaggle/input` → pinned RAM → VRAM (`gpu_count: 2`, `Tesla T4`):**
  - Target: `/kaggle/input/models/zainzulu/sdxl-unet-fp16-bench/pytorch/v1/1/diffusion_pytorch_model.fp16.safetensors` (`4897.26 MiB`)
  - Elapsed **`28.89 s`** → **`169.52 MiB/s`** (`VmHWM: 0.637 GiB`)
  - Verdict: **`RATE_LIMIT_SHIELD_ONLY (150–300 MB/s)`** — virtually tied with unauthenticated HF Xet (`173.39 MiB/s` in `28.24 s`).
  - Takeaway: pull public HF weights directly via HF Xet (`HF_XET_HIGH_PERFORMANCE=1`); reserve Kaggle's `429.5 GB` Private Models/Datasets for custom quantized weights, LoRAs, and HF rate-limit / offline-run shielding.
- **Test 3 — Egress manifest (`/kaggle/working`):** `working_used_gib: 0.0` / `19.518 GiB` (`pass_under_19_5_gib: true`); wrote `test1_receipt.json` (`323 B`, `sha256: 58eb5f0959807156c4b571766f1d94091797fb20f48a35d98938e37f6c10d55f`) and `egress_manifest.json`.
  - **Local verification: `PASS (local sha256 verified)`** — `kaggle kernels output zainzulu/notebooka1c1cca70c` returned a matching `test1_receipt.json` hash.

---

## 6. `kgrun` & Official Kaggle Jupyter Server Grounding (`2026-12-24`, `MEASURED`)

Detail log: [2026-12-24-discovery.md](2026-12-24-discovery.md). No JWE URLs, tokens, or secrets are recorded.

- **Live E2E Smoke Test (`MEASURED`, `2026-12-24 15:57 IST`):**
  - Local `kgrun probe` returned `{"ok":true,"kernels":{"ok":true,"status":200},"health":{"ok":true,"status":200}}`.
  - `kgrun serve --listen 127.0.0.1:18080` streaming `POST /v1/chat/completions` (`stream: true`, `include_usage: true`, `tools: [get_weather]`) on `Mellum2.1-12B-A2.5B-Thinking` delivered `97.68 tok/s` decode (`138` tok in `1.40s`), `433.86 tok/s` prompt eval (`167` tok in `0.38s`), valid `reasoning_content`, `tool_calls` with `"index": 0` and `{"city": "Kolkata"}`, `finish_reason: "tool_calls"`, `usage`, and `data: [DONE]`.
- **Bootstrap `SIGHUP` Bug & Fix (`MEASURED`):**
  - Plain `&` in `kaggle/bootstrap.sh` (since replaced by `internal/supervisor/supervisor.sh`) caused IPython `!curl ... | bash` exit to kill `llama-server` (`health: 500`).
  - Wrapping with `nohup env CUDA_VISIBLE_DEVICES=0 ... </dev/null` kept `PID 215` alive and healthy in `5s`.
- **Revised `0d` Idle Cutoff (`MEASURED`):**
  - Earlier `23-min` soak was a false positive. Kaggle's true idle cutoff is `~40 min` (`MEASURED`): `5-min` `GET /api/kernels` pings returned `HTTP 200` through `15:37:39 IST` and flipped to `HTTP 404` at `15:42:40 IST` (`~42 min` after the `15:00:45` cell) when Kaggle prompted `"continue editing?"`.
  - `GET /api/kernels` does **NOT** reset the `~40-min` idle timer.
  - Jupyter kernel WebSocket `execute_request` (`pass`) `45-min` soak remains `GAP` (deferred, out of scope for PR #3).
- **FP16 KV Context Sweeps on `1x T4` (`MEASURED`, `2026-12-24`):**
  - `64K` (`65536`) FP16 KV: 97-tool `delegate_task` cold `52,987 ms` vs warm `12,379 ms` (`4.28x` KV prefix reuse; `llama-server` LCP `f_sim=0.999`, `f_keep=1.0`, zero HTTP `400`).
  - `128K` (`131072`) FP16 KV: zero OOM, `1487.8 tok/s` prompt eval, `76.6 tok/s` decode.
  - Cold HF streaming startup `~86s` (`MEASURED`); private Kaggle Dataset `/kaggle/input` verified-in-place startup `~5-10s` (`ESTIMATE`, zero code changes, `429.5 GB` private storage `DOCUMENTED`).
- **Zero-Egress Qwen3.6-35B-A3B Staging (`MEASURED`, `2026-12-24`):**
  - Staged `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` (`22.1 GB` / `21.1 GiB`, pinned HF revision `4a3a39659678d382ccdb388bced90e5a711cd5ea`, `unsloth/Qwen3.6-35B-A3B-GGUF`) into private dataset `zainzulu/qwen3-6-35b-a3b-gguf` via CPU-only Kaggle Notebook (`Accelerator: None`, `Internet: On`): HF Xet `249 MB/s` download / `184 MB/s` reconstruction, SHA-256 `ac0e2c1189e055faa36eff361580e79c5bd6f8e76bffb4ce547f167d53e31a61` verified in place, `kagglehub.dataset_upload` `101 MB/s` (`03:39`), `0` laptop bytes, `0` GPU quota; `/kaggle/working` `19.5 GiB` cap bypassed via container `/tmp` (`57.6 GiB`) + direct dataset upload.
  - Kaggle Upload Data alternatives fail for `20+ GiB` HF GGUFs: `Link -> Remote URL` fails on HF Xet/LFS redirects (`Failed to access file`, `MEASURED`); `File` banned (multi-GB laptop upload); `Notebook output` blocked by `/kaggle/working` `19.5 GiB` cap.
  - Qwen3.6-35B-A3B live `T4 x2` (`MEASURED`, `2026-12-24`): `n_ctx=131072` FP16 KV with `--split-mode layer` and `cuda_visible_devices=0,1`; GPU 0 `12,645 MiB` + GPU 1 `12,097 MiB` = `24,742 / 30,720 MiB` (`24.16 GiB`, `5.84 GiB` headroom); `9.2 s` model load (`model_source=kaggle_input`); `1,661.33 tok/s` prefill on `24,504` tok Pi prompt; `64.01 tok/s` decode @ `0.5K` / `56.58 tok/s` @ `27.9K`; `f_keep=1.000`; graph reallocs `0/0`; Pi `kaggle/qwen3.6-35b-a3b` `~9 s` PASS.
  - Model-agnostic `kaggle_dataset` auto-mount fallback (`DOCUMENTED`): manifest models/engine optional `<owner>/<slug>` handle, safe-handle validation, non-fatal `python3` `kagglehub.dataset_download` when `/kaggle/input` misses, SHA-256 verify in place, otherwise clean `/tmp/kgrun` cache or HF fallback; `/kaggle/input/datasets/<owner>/<slug>/...` mount path.
- **Mellum Completion Workflow Additions (`DOCUMENTED`):**
  - Explicit target `cwd` contract for Kaggle-backed Pi subagents (`t3_project_list` + `target.projectId` + `Working directory (cwd): <TARGET_DIR>` in `delegate_task.task`, avoiding `~/.t3/scratch`; raw `pi` CLI uses `(cd "$TARGET_DIR" && ...)` since `pi` has no `--cwd` flag).
  - Read-only OptMem inside Pi subagents (`OPTMEM_RO=1 OPTMEM_SUBAGENT=1 optmem --read-only --cwd <TARGET_DIR> wake|status|recall|zoom`; subagent `note`/`nap`/`sync`/`forget` banned; main orchestrator owns writes).
  - Local `/tmp/kgrun.log` (UTC RFC3339 lifecycle, scrubbed errno/errors) and remote `/tmp/kgrun/llama-server.log` (`event=startup`, `event=vram_snapshot`, `tok/s`/LCP, `event=ready`) telemetry.
  - Q1 decision gate (`Sat 2026-12-26 05:30 IST`) and ToS §4.3 boundaries remain intact; zero files changed in `fantastic25hippo/colab` and defaults untouched.

---

## 7. Dec 25 T4 x2 Engine, Shootout, Live Profile & Tooling (`2026-12-25`)

### 7.1 Locked T4 `sm_75` Engine Build (`llama.cpp` `b13710` / `5090ef2`)
- **Build spec (`DOCUMENTED` / `MEASURED`):** `ggml-org/llama.cpp` tag `b13710` (`5090ef2`), zero patches, `GGML_CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES=75`, `GGML_NATIVE=OFF` (`AVX`/`AVX2`/`FMA`/`F16C` for Kaggle + Colab CPU portability), `GGML_CUDA_FA=ON`, `GGML_CUDA_FA_QUANTS="f16-f16"`, `GGML_CUDA_GRAPHS=ON`, `GGML_CUDA_FORCE_MMQ=OFF`, `GGML_CUDA_NCCL=OFF`, `BUILD_SHARED_LIBS=OFF`.
- **ABI gates (`MEASURED`):** `GLIBC_2.38` (`<= 2.39`), `GLIBCXX_3.4.32` (`<= 3.4.32`), links `libcudart.so.13` / `libcublas.so.13` / `libcublasLt.so.13`, zero `libnccl.so`, `cuobjdump` `sm_75` ELF verified. Kaggle CPU image has no `nvcc` (`MEASURED`), so CUDA builds require a GPU session.
- **Published artifacts (`DOCUMENTED`):**
  - Kaggle Dataset: `zainzulu/kgrun-engine-t4` (`datasets/zainzulu/kgrun-engine-t4/llama-server-t4-sm_75-cu130-5090ef2.tar.gz`, extracted binary `datasets/zainzulu/kgrun-engine-t4/llama-server`).
  - HF mirror: `avgrocketman/colab-compile-cache @ cf10fabb5c4f0b6b4fafe3ff6257c810902efa83` — `cpp/llamacpp/5090ef2/t4-sm_75-cu130/llama-server-t4-sm_75-cu130-5090ef2.tar.gz`.
  - Checksums: `tar_sha256: d2e6b5a1e331d0db81199222dbd9a8ed2ad6d7817e2dbdffbe24aa8dfffc19f3`; `binary_sha256: 7712c567c230d2f9f0caf95860c8bd8c087df28367b96ead6c55f13181223e2f`. Replaced old `7de1119f` T4; L4 untouched.
  - `qwen3.6-35b-a3b` manifest flags (`DOCUMENTED`, historical manifest): `gguf_size_bytes: 22134528992`, `cuda_visible_devices: "0,1"`, `split_mode: "layer"`, `n_ctx: 131072`, `kv_type: "f16"`, `extra_args`: `["--jinja", "-np", "1", "--flash-attn", "on", "--metrics", "--spec-type", "ngram-mod"]`.

### 7.2 Zero-HF Boot & `Qwen3.6-35B-A3B` Single-Agent Shootout (`MEASURED`, `128K` FP16 KV, `--split-mode layer`, `-np 1`)
- **Session 1 `G0 PASS` (`MEASURED`, `2026-12-25T15:40:17+05:30`, `EU-peak`):** Zero-HF boot (`engine_source=kaggle_input`, `model_source=kaggle_input`, `bootstrapped=true`), wall `115.6s`, ready `111.6s` (engine `6.5s`, resolve `2.8s`, verify `0.22s`, `llama_ready` `101.4s`), VRAM `12,645 + 12,097 MiB`. *(Prior `2026-12-25T02:34:41+05:30` `US-peak` `G0 FAIL` fell back to `engine_source=hf` because the engine dataset held extracted `llama-server` instead of the manifest `.tar.gz`; fixed in PR `#10`.)*
- **Pre-`b13710` Baseline (`7de1119f`, `MEASURED` / `DERIVED`):** short (`509` tok) `pp 583.24` / `tg 64.35` tok/s; med-cold (`11,349` tok) `pp 1,894.22` / `tg 60.16` tok/s; med-warm (`f_keep 0.99965`) `tg 60.09` tok/s; GPU0/1 SM `59/62%`, power `64.7/68.3W`, Mem `35/42%`; `DERIVED` MBU `~17.8–19.1%`.
- **`b13710` T4 x2 Shootout (`MEASURED`):**

| Config | Warm Decode | Result / Verdict | Notes |
| --- | --- | --- | --- |
| `--flash-attn off` | — | **OOM** | `--flash-attn on` mandatory on `128K` FP16 KV |
| `--flash-attn on` | `61.5 tok/s` | Baseline | Clean `b13710` reference |
| `--spec-type ngram-mod` | **`75.5 tok/s`** | **PROMOTED** | **`+23%`**, `0` extra VRAM, exact parity PASS |
| MTP (`mtp_n2`) | `79.6 tok/s` | **REJECTED** | `-24%` prefill regression, only `1,373 MiB` free VRAM (`unsloth/Qwen3.6-35B-A3B-MTP-GGUF` staged separately in `zainzulu/qwen3-6-35b-a3b-mtp-gguf`; working dataset untouched) |
| `--split-mode tensor` / `-sm row` (historical trial, not a shipped mode) | — | **NO-GO** | PCIe `PHB`; `llama-bench -sm row` returned `0` rows; 4 open `llama.cpp` bugs (`#29466`/`#30075`/`#23294`/`#27110`) + `-40%` PCIe all-reduce penalty; `TestStaticToSLint` guard kept |
| `-ub` sweep (`512` / `1024` / `2048`) | — | **`-ub 512` winner** | `1024`/`2048` burn VRAM for minimal prefill gain |

### 7.3 Live `profile.sh` Hardware, `dmon`, and Isolated `nsys` Ground Truth (`MEASURED`, `e0d83d4` + `944e559`)
- **Hardware & Memory Layout (`MEASURED`):** `GPU0 <-> GPU1 = PHB`, PCIe Gen 3 x16, `70.0W` TDP, `1590 MHz` max SM, `5001 MHz` max Mem, 4-core Xeon @ `2.00GHz`, `32,098 MiB` RAM; `41/41` layers offloaded (`CUDA0`: `10,545.58 MiB` model + `1,280.00 MiB` KV + `33.50 MiB` RS; `CUDA1`: `10,037.76 MiB` model + `1,280.00 MiB` KV + `29.31 MiB` RS; `USE_GRAPHS=1`, `FA_QUANTS=f16-f16`).
- **Active `dmon` (`MEASURED`):** `81–83%` SM avg (`100%` peak), `96.6%` active duty, `61.5–61.9W` avg (`73–74W` peak), `66–70°C`, SM clocks dropping to `1143–1195 MHz` (`mclk` locked at `5000 MHz`) → **70W TDP power-cap throttled, NOT thermal**.
- **Isolated `nsys` (`launch`/`start`/`stop`, zero load noise, `MEASURED`):** `81.3%` GPU-busy prefill; **`82.3%` GPU-busy decode** — `Q8_0` `mul_mat_vec_q` `42.6%`, `Q6_K` `lm_head` `12.5%` (`2.73 ms/tok`), `Q4_K` `10.1%`, `Q5_K` `7.8%`, `gated_delta_net` `3.2%`, `flash_attn` `1.2%`, `dtod 0 ns`, `279` CUDA graph launches.

### 7.4 Tooling Landed (`PRs #10`–`#14`, `main @ 944e559`) & Kaggle Operational Gotchas (`MEASURED` / `DOCUMENTED`)
- **Tooling summary (`DOCUMENTED`, `888/900` Go LOC):**
  - PR `#10` (`3672ce8`): RAM-only `$XDG_RUNTIME_DIR/kgrun.url` + `save-url`; fast `/kaggle/input` GGUF byte-size + 4-byte magic verify (`<0.05s`; `KGRUN_STRICT_LOCAL_SHA=1` for full SHA-256).
  - PR `#11` (`1d3c14a`): pinned `b13710` + `--flash-attn on --metrics --spec-type ngram-mod`, `telemetry_boot.json` + bounded `dmon` FIFO rotator (`KGRUN_TELEMETRY=1`), initial `kaggle/profile.sh` (since replaced by `internal/qualify/runner.go` profiling flow), Session 1 `G0 PASS` CSV row.
  - PRs `#12` (`8880edc`), `#13` (`e0d83d4`), `#14` (`944e559`): reusable pure-Bash+awk `kaggle/profile.sh` (since replaced by `internal/qualify/runner.go` profiling) with read-only `/kaggle/input` staging, `b13710` `/metrics` names, `dmon_active` vs `dmon_overall`, isolated `nsys` prefill/decode, unified `hardware_profile` in `bootstrap.sh` + `profile.sh` (since replaced by `internal/supervisor/supervisor.sh` + `internal/qualify/runner.go`), and `-lv 4` `log_hints`.
- **5 Operational Gotchas (do NOT re-hit):**
  1. `/kaggle/input` mounts `0444`/read-only — binaries must be staged into `/tmp/kgrun/bin` with `chmod +x`.
  2. `b13710` renamed Prometheus speculative counters to `llamacpp:spec_decode_num_draft_tokens_total` / `llamacpp:spec_decode_num_accepted_tokens_total`.
  3. `b13710` requires `-lv 4` to emit startup KV/layer-split/FA/CUDA-graph lines parsed by `log_hints`.
  4. Kaggle driver `580.178.04` requires `clocks.max.memory`, `clocks.current.memory`, and `clocks_event_reasons.*` (`clocks.*.mem` and `clocks_throttle_reasons.*` fail/return empty).
  5. Kaggle CUDA 13.0 `nvidia-smi dmon` includes extra columns (`jpg`/`ofa`), requiring header-driven column mapping rather than fixed indices.

---

## 8. Remaining Probes, Open Threads & Reliability Ledger
1. ~~**Test 1**~~ — **DONE** (`RATE_LIMIT_SHIELD_ONLY`, see §5).
2. ~~**Test 2**~~ — **DONE** (PASS, see §3.2). **Test 2b (Optional):** repeat Test 2 with a quantized `<= 14B` Milestone 2 I2V checkpoint (e.g., `Wan2.2-Animate-2-14B` INT4/FP16).
3. ~~**Test 3**~~ — **DONE** (Kaggle-side and local sha256 verified).
4. **Remaining sampling through Sat 2026-12-26 05:30 IST:** `6` interactive (`3/9` logged: Dec 23 + Dec 25 `02:34` + Dec 25 `15:40`) and `2` headless batch (`1/3` logged: Dec 24 `00:16`).
5. **Open Threads (`GAP`):**
   1. Session 2 E2E reliability run on `main @ 944e559` (`kgrun up` + Pi/T3, verifying `telemetry_boot.json` `hardware_profile.gpus`, logging CSV row).
   2. Next performance direction given `nsys` ground truth (decode is `82.3%` GPU-busy and memory-bandwidth-bound on `Q8_0` matvecs + `Q6_K` `lm_head` under a `70W` power cap—not PCIe/attention/CUDA-graph bound; remaining headroom requires quant/model changes or TPU `v5e-8`).
   3. Optional test hygiene: add a negative assertion in fake `nvidia-smi` stubs (`tests/bootstrap_test.go`, `tests/profile_test.go`) rejecting `clocks.current.mem`.

### `kaggle_reliability.csv`
```csv
ts_ist,window,accel,mode,assign_sec,censored,alive_30m,notes
2026-12-23T23:00:00+05:30,US-peak,T4x2,interactive,TBD,false,true,hw profile + HF Xet 335-745MB/s (173.39 MiB/s wall) + SDXL Test 2 PASS (2.161x replicas, 0.003% split)
2026-12-24T00:16:00+05:30,US-peak,T4x2,batch_save_run_all,780,false,na,Test 1 cold /kaggle/input 169.52 MiB/s (28.89s, VmHWM 0.637 GiB, RATE_LIMIT_SHIELD_ONLY) + Test 3 manifest PASS
2026-12-25T02:34:41+05:30,US-peak,T4x2,interactive,132,false,na,G0 FAIL zero-HF-pull: engine_source=hf (kaggle_input miss: engine dataset has llama-server not tar.gz) model_source=kaggle_input; qwen3.6-35b-a3b 128K f16 layer; ready 131.8s
2026-12-25T15:40:17+05:30,EU-peak,T4x2,interactive,112,false,na,G0 PASS zero-HF-pull engine_source=kaggle_input model_source=kaggle_input bootstrapped=true wall 115.6s ready 111.6s; qwen3.6-35b-a3b 128K f16 layer T4x2; short/med-cold/med-warm tg 64.35/60.16/60.09 tok/s
2026-12-26T19:13:54+05:30,EU-peak,T4x2,interactive,na,false,na,PR5 PASS verify-1798292634+1798293299 plan fedb2c0df9b34f583b0b8aa59697af3e6a83cccc1d3e3b1d3f414e8bca45ee85 zero-HF engine_source=kaggle_input model_source=kaggle_input fast_size_magic cold 73.50s hot-swap 9.38s parity 30/30 soak 105/105 overall_pass=true peak_vram [12721 12107] MiB
2026-12-27T00:41:37+05:30,US-peak,T4x2,interactive,na,false,na,54865a1 verify-1798312297 plan 6e0398c8592887a38b43df4cd933d5f14685168b5ff0f1e2464e6b3ba2c59c95 zero-HF engine_source=kaggle_input model_source=kaggle_input fast_size_magic cold 85.87s overhead 4.93s warm 13.52s overhead 4.51s noop 2.81s parity 30/30 soak 105/105 overall_pass=true peak_vram [12721 12107] MiB; step5 serial N=32 prewarm 20.45s + launch 9.76s = 30.21s PASS
```

---

## 9. PR 5 Live `T4 x2` Verification Gate & Promotion (`2026-12-26`)

- **Live verify receipts (`MEASURED`, `verify-1798292634` + `verify-1798293299` on `feat/v1-pr5-live-gate-promotion`, plan `fedb2c0df9b34f583b0b8aa59697af3e6a83cccc1d3e3b1d3f414e8bca45ee85`):**
  - **Zero-HF boot (`MEASURED`):** `engine_source: "kaggle_input"`, `model_source: "kaggle_input"`, `verify_mode: "fast_size_magic"`; cold boot `73.50 s` (`launch_to_ready: 72,302 ms`, `stage: 927 ms`, `probe: 121 ms`), warm hot-swap `9.38 s` (`launch_to_ready: 8,542–8,589 ms`, `stage: 541–569 ms`).
  - **Live `interactive-coding` suite (`MEASURED`, `fixture_sha256: 067d304b1ec08756e76111b9940dcf19378b94d3d476933b6d2abb1976ffd25e`, `overall_pass: true`):**
    - **Tool-call parity (`MEASURED`):** `30/30` (`schema_failures: 0`, `arg_failures: 0`, `finish_reason_failures: 0`); notes prior `29/30` `tc-12-search_symbol-auth` root cause (undescribed `scope` schema parameter -> `"package auth"` vs `"auth"`; clarified schema description while keeping strict exact evaluator) (`DOCUMENTED`).
    - **Multi-turn soak (`MEASURED`):** `105/105` (`stderr_sink: "file"`, `0` OOM/hang/HTTP/timeout, `post_soak_vram_delta_mib: 0`).
    - **Pi E2E via loopback proxy (`MEASURED`):** `ok: true`, `cold_ms: 1063`, `warm_ms: 569`, `tool_calls_ok: true`.
    - **Throughput & KV reuse (`MEASURED`):** cold 16K `pp 1483.62 tok/s`, `ttft 3045.78 ms`, `tg 63.51 tok/s`; warm 16K `ttft 580.60 ms`, `tg 64.80 tok/s`, `kv_reuse_f_keep: 1.0`.
    - **VRAM headroom (`MEASURED`):** `vram_pre_mib: [105, 3]`, `vram_post_mib: [12697, 12083]`, `peak_vram_per_gpu_mib: [12721, 12107]` (`12,721 MiB <= 14,000 MiB` experimental bar & `<= 14,336 MiB` safety ceiling).
  - **Post-bench `dmon` (`MEASURED`):** `dmon_active` `371` samples (`100%` duty, SM avg `41.62%` / peak `100%`, mem avg `36.35%` / peak `53%`, pwr avg `62.07 W` / peak `107 W` transient, pclk avg `1497.05 MHz` / peak `1590 MHz`, mclk `5000 MHz`, temp avg `65.87°C` / peak `76°C`, asymmetry `1.96 W` / `5.43°C` / `4.99%` SM); `dmon_overall` `430` samples (`86.28%` duty).
  - **Populated `nsys` 2025.3.1 (`MEASURED`, `cuda_gpu_trace` `11 MB` CSV via URL-safe base64 chunked transfer + preamble scanner):** `compute_ms_by_gpu: [374.31, 410.35]`, `compute_overlap_pct: 0%` (layer split), `allreduce_pct: 0%`, `idle_bubble_pct: 24.75%`, `event_sync_calls: 396`, `graph_launch_calls: 270`, `micro_graphs_per_step: 8.44`, `htod_ns: 438,873`, `dtoh_ns: 12,660,668`, `dtod_ns: 401,720`, `mem_size_bytes` HtoD `970,981 B` / DtoH `172,210,782 B` / DtoD `69,063,409 B`, top kernels Q8_0 `mul_mat_vec_q` (`23.26%` + `11.35%`), Q6_K `lm_head` (`11.37%`), Q4_K (`8.94%`), Q5_K (`6.88%`), `gated_delta_net` (`3.38%`).
  - **Strata/Maya feasibility findings (`MEASURED`):** `cgroup_memory_max_mib: 30720 MiB` (recorded in `configs/hardware/t4x2.json`), `rlimit_memlock_bytes: 8388608` (`8 MiB`), `cuda_pinned_max_mib: 4096 MiB` (`4 GiB` pinned-memory cap), `/kaggle/input` `input_seq_read_mib_s: 1324.63–3093.25`, `input_rand_4k_mib_s: 912.56–1014.88`, `input_rand_256k_mib_s: 5359.13–6477.82`, `p2p_matrix: [[true,false],[false,true]]` (`PHB`, no direct P2P on this VM), `ecc_mode_current: Enabled` on both T4s.
  - **Hot-swap & teardown (`MEASURED`):** `kgrun stop --keep-proxy --vram-timeout 15s` -> `killed_engine: true`, `killed_dmon: true`, `vram_used_mib: [105, 3]` (`<= 256 MiB`/GPU), `REMOTE_PS_CLEAN`; hot-swap `kgrun up` -> `READY` (`9.38 s`, `kaggle_input`); final `kgrun stop` -> `stopped_proxy: true`, `vram_used_mib: [105, 3]`, `REMOTE_PS_CLEAN`, `LOCAL_PS_CLEAN`.
  - **Promotion (`DOCUMENTED`):** `qwen3.6-35b-a3b-ud-q4km` promoted to `status: "active"` and `configs/defaults.json` `default_model` set to `"qwen3.6-35b-a3b-ud-q4km"`.

---

## 10. Cold-Boot Control-Plane Collapse & Serial Prewarm Receipts (2026-12-26 – 2026-12-27)

- **Step 1 `Lab-Sweep` (`MEASURED`):** `/kaggle/input` backed by `fuse.gcsfuse` (`read_bytes=0`); Probe 0 cold `282.07 MiB/s` PASS; H2 `N=32` separate per-worker `os.open` fds `985 MiB/s` / full-file `1,021.7 MiB/s` (`2.292x`, peak `22.8 GiB`, PASS) while shared-fd `pread` on `fuse.gcsfuse` stalls/hangs; H1 (`--load-mode none` `111.3 s` vs `mmap` `47.8 s`), H3 overlapped (`median 46.5 s > 35 s`, gcsfuse contention), and H4 (`posix_fadvise(WILLNEED)` `0.0061%` no-op) KILLED.
- **Step 2 PR `#23` (`54865a1`, `MEASURED` / `DOCUMENTED`):** Control-Plane Collapse (config-first `CollectGPU` skip + `ctypes` `libcudart` SONAME probe, 1-shot base64 `StageAndStart` + prior-engine stop, short-circuits); Step 3 live `T4 x2` gate (`verify-1798312297`, plan `6e0398c8592887a38b43df4cd933d5f14685168b5ff0f1e2464e6b3ba2c59c95`): cold overhead cut `22.57 s -> 4.93 s` (`-78%`, cold total `85.87 s`), warm `24.95 s -> 13.52 s` (overhead `4.51 s`), noop `2.81 s`, `kgrun verify` `overall_pass=true` (`30/30` parity, `105/105` soak, `pi_e2e` ok, peak VRAM `[12721, 12107]` MiB, `p2p` all-true); `nsys` absent `GAP`.
- **Step 3 Serial `N=32` Separate-fd Prewarm (`MEASURED` / `DOCUMENTED`):** `t_prewarm 20.45 s` (`1,032 MiB/s`) + `t_launch 9.76 s` = `30.21 s <= 35 s` PASS (`-50.7 s` vs `80.94 s` cold load on `54865a1`), RAM delta `+22.22 GiB` (`22,756.51 MiB`, read-only inherited cgroup high-water `27,459.57 MiB`), `0/0/0` OOM, clean teardown VRAM `[105, 3]` MiB; staged as `kgrun-vm prewarm` in the 1-shot `StageAndStart` bundle with `5 GiB` RAM headroom guard, `mincore >= 90%` warm fast-skip, per-worker `os.open` fds, and fail-open behavior.


---

## 11. Phase 1 Live `T4 x2` Sweep (`2026-12-28`, `7635c1fd` / `b13743`)

- **Setup (`MEASURED`, `/tmp/sweep_results.json`, started `2026-12-28T09:50:16Z` / `15:20 IST`):** Engine `llamacpp-t4-7635c1fd` (`version: 1.2.0-dev (build 1, commit 7635c1f)`, config version `b13743`), archive SHA-256 `f9496ae8...` and binary SHA-256 `b4a8feae...` verified in place from `zainzulu/kgrun-engine-t4`; driver `580.178.04`, CUDA `13.0`; topology `PHB`; `p2p=[[true,true],[true,true]]`; idle VRAM `[0, 0]` MiB. Model sizes measured from `/kaggle/input`: Qwen3.6-35B-A3B `22134528992` B (`20.614` GiB), Muse-Glimmer-1.5-30B `15686273120` B (`14.609` GiB), both `GGUF` magic `47475546` OK. `GAP`: Muse `artifact.files[0].sha256` is still the 64-zero placeholder (`verify_mode=fast_size_magic`); content SHA-256 not measured.
- **Preflight regression checks (`MEASURED`):** PR `#22307` check `triggered=false`, `supports_no_cache_idle_slots=true`, zero suspect lines, initial boot `rc=0`; `flash_attn_warning_count=0` on every run; clean teardown VRAM `[0, 0]` MiB, zero stray `llama-server`/`dmon` processes (`ps_clean=true`).
- **Step 1 `-sm tensor` vs `-sm layer` (`MEASURED`):**
  - Qwen3.6: layer `pp 916.244 tok/s`, `tg 69.477 tok/s`, launch `8049 ms`, peak VRAM `[10939, 10425]` MiB; tensor `pp 1041.487 tok/s`, `tg 79.803 tok/s`, launch `9825 ms`, peak VRAM `[10873, 10873]` MiB -> `tensor_default` winner (`+13.7%` pp / `+14.9%` tg, `DERIVED`).
  - Muse-Glimmer: layer `pp 337.761 tok/s`, `tg 15.084 tok/s`, launch `56908 ms`, peak VRAM `[7453, 7655]` MiB; tensor `pp 470.179 tok/s`, `tg 18.434 tok/s`, launch `7264 ms`, peak VRAM `[7583, 7583]` MiB -> `tensor_default` winner (`+39.2%` pp / `+22.2%` tg, `DERIVED`).
  - Gate note (`MEASURED`): `unlocked_direct_p2p=false` (P2P was already all-true in preflight; NCCL env tuning stopped). `gate.plan_b_ik_llama_note` still contains boilerplate `locked -sm layer` / Plan B `ik_llama.cpp`, while `global_winner` selected `split_mode=tensor` (`env={}`, `extra_args=[]`); flagged as an audit caveat, not a transport regression.
- **Step 2 CUDA graphs (`MEASURED` / `GAP`):** In `llama.cpp` `7635c1fd`, `ggml_cuda_graph::is_enabled()` checks `getenv() != nullptr` (`DOCUMENTED`/`DERIVED` from source behavior), so `GGML_CUDA_DISABLE_GRAPHS=0` and `=1` BOTH test the disabled state. Both Step 2 runs therefore measured graphs-disabled: Qwen tensor `=0` `pp 360.65` / `tg 32.034` vs `=1` `pp 1044.329` / `tg 74.159`; Muse tensor `=0` `pp 443.342` / `tg 15.412` vs `=1` `pp 435.753` / `tg 13.753`. Greedy parity was exact across both runs (`text_equal=true`, `tokens_equal=true`; Qwen content SHA-256 `ad3e51a1...`, token-ids `23f94307...`; Muse content SHA-256 `63499659...`, token-ids `2e301610...`), with identical `graphs_reused` counters (`159` Qwen, `123` Muse). Step 1 ran with `GGML_CUDA_DISABLE_GRAPHS` **unset** and achieved Qwen `1041.487`/`79.803` and Muse `470.179`/`18.434` (`MEASURED`). An isolated graphs-enabled-vs-disabled A/B (unset vs non-null) is `GAP`; shipped configs keep `GGML_CUDA_DISABLE_GRAPHS` unset. Step 3 runs set `=0`, hence also graphs-disabled under presence semantics.
- **Step 3 `-np 4` / `-np 8` `8K-32K` VRAM cliff scan (`MEASURED`):** Qwen tensor `-np 4`: ctx `8K/16K/32K` peaks `[11097, 11097]` / `[11177, 11177]` / `[11337, 11337]` MiB, headroom `4263/4183/4023` MiB, aggregate `26.448/82.097/77.192 tok/s`; `-np 8`: peaks `[11471, 11471]` / `[11551, 11551]` / `[11713, 11713]` MiB, headroom `3889/3809/3647` MiB, aggregate `94.053/84.907/97.541 tok/s`. No cliff/OOM inside `8K-32K`; all six runs stay below the `14000` MiB experimental bar (`min_headroom_mib=3647` at `-np 8` / `32K`). For `-np 8 @ 32K` (`11713 MiB` peak), headroom is `3647 MiB` vs `15360 MiB` GPU total (`MEASURED`/`DERIVED`) and `2287 MiB` vs `14000 MiB` model bar (`DERIVED`). Behavior beyond `32K` is `GAP`.
- **Step 3 `cache_prompt` TTFT (`MEASURED`):** cold `1428.732 ms` -> warm `146.642 ms` (`9.743x`, `DERIVED`), peak VRAM `[10843, 10843]` MiB, headroom `4517` MiB.


---

## 12. Hillclimb Rungs 1–4 & Gap-Closer Receipts (`2026-12-28`, `7635c1fd`)

- **Setup (`MEASURED` / `GAP`):** `hillclimb_results.json` records only engine prefix `7635c1fd` (`GAP` for full binary SHA in that file); full binary SHA-256 `b4a8feae0d65c21517e0137d43bb39de79f5c22b18028ebe2245dc90acea88c9` was verified in Phase 1 and `gapclose_results.json`; `libggml-cuda.so` SHA-256 `579c9915...`. Idle VRAM `[0, 0]`, clean teardown `VRAM [0, 0]` + `ps_clean=true` after both sweeps. Sources: `/tmp/hillclimb_results.json`, `/tmp/gapclose_results.json`, `/tmp/gapclose_r2_nodebug.json`.
- **Rung 1 P2P unlock (`MEASURED`):** Script ran with `NCCL_DEBUG=INFO` and `NCCL_DEBUG_SUBSYS=INIT,P2P,GRAPH`; `r1_default` was `c=4096 / n=32 / no-warmup`. Default NCCL logged `4` SHM transport lines / `0` P2P; `NCCL_P2P_LEVEL=SYS` + `NCCL_SHM_DISABLE=1` logged `4` P2P lines / `0` SHM (`P2P_UNLOCKED`). Qwen default short `pp 171.53 / tg 59.94 / eff 34.48 tok/s`, VRAM `[10795, 10795]` MiB, `fa_warnings=0`.
- **Rung 2 spec tuning (`MEASURED`):** Qwen baseline `pp 160.13 / tg 77.46 / eff 64.52` (VRAM `11125`) -> `ngram-mod` `210.68 / 76.00 / 65.91`; MTP `142.17 / 75.43 / 61.17` (`accept 50.88%`). Muse `dflash -sm tensor` ABORT exit `-6` (`GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_0)` at `ggml-backend-meta.cpp:587`); Muse `dflash -sm layer` `170.42 / 16.77 / 16.28` (`accept 20.42%`, VRAM `[9241, 9571]` MiB) beat Rung 2 `-sm layer` baseline (`164.54 / 14.17 / 13.81`) and Rung 2 `-sm tensor` P2P run (`211.44 / 12.70 / 12.49`, `33.11 s` startup, transport unlogged), and was only below `supp_muse_default` (`19.24`, default env, transport unlogged) and prior Phase 1 `-sm tensor` (`18.434`) — split-mode/NCCL/startup confounds noted (`MEASURED`/`DERIVED`). `draft-mtp` / `draft-dflash` stay OFF in shipped configs.
- **Rung 3 `-np 8` scaling (`MEASURED`):** `c/np` = `8K` / `16K` per slot, `79`-tok prefill-inclusive `agg`: `q8_0` `152.06` (64K, VRAM `[11467, 11467]`, HR `3893`) / `150.01` (128K, VRAM `[11943, 11943]`, HR `3417`); `f16` `149.62` (64K, VRAM `[11677, 11677]`, HR `3683`) / `148.11` (128K, VRAM `[12325, 12325]`, HR `3035`); all fit `< 14,000 MiB`, `0` FA warnings. Matched `q8_0` savings `156–382 MiB` (`DERIVED`: 64K np1 `156`, 64K np8 `210`, 128K np8 `382`); 128K `q8_0` np8 max `11943 MiB`, `exceeds_14000_mib=false`.
- **Rung 4 CUDA graphs (`MEASURED`):** `hillclimb_results.json` `r4_*` single-run env unset vs `=1` A/B: Qwen `pp 189.30 / tg 73.71` vs `215.73 / 73.93`; Muse `210.82 / 13.97` vs `226.37 / 15.00`; `fa_warnings=0`, `via_p2p_count=0` (transport unlogged, `NCCL_DEBUG` unset); throughput spreads were `0.3%–12.3%` (`DERIVED`), not `±1.1%`.
- **Gap 1 `NCCL_DEBUG=INFO` (`MEASURED`):** Qwen default `tg 77.70` vs P2P `80.75` (`+3.93%`, `DERIVED`; pp `189.84 vs 202.05`); Muse default `14.515` vs P2P `14.70` (`+1.27%`, `DERIVED`; pp `213.36 vs 218.76`); `parity=equal` all runs. Superseded by Gap 1b because production runs keep `NCCL_DEBUG` unset and Gap 1b used `n=3` interleaved no-debug pairs (cold-first startup pattern was similar in debug and no-debug, and Muse drift was larger in no-debug).
- **Gap 1b NO-DEBUG `n=3` interleaved (`MEASURED`):** Qwen3.6 P2P `80.28` vs default `77.87` (`+3.09%`, `DERIVED`; 3/3 pairs `+2.82%/+2.91%/+3.57%`, pp `206.41 vs 194.77`, `parity=equal`); Muse P2P mean `16.83` vs default `17.51` (`-3.87%`, `DERIVED`; mixed paired deltas `-6.01% / +5.07% / -10.74%`, monotonic drift `20.31 -> 13.80`), resolving earlier `-34%` as drift not P2P penalty (`DERIVED`). Transport was unlogged (`NCCL_DEBUG` unset in all runs).
- **Gap 2 `99,451`-token single-slot Qwen3.6 (`MEASURED`):** Single-run comparison: `f16` `56.04 tok/s` (`[12221, 12221]` MiB, HR `3139/1779`) vs `q8_0` `32.35 tok/s` (`-42.3%`, `DERIVED`, `parity=False`, mismatch idx 7: token `4434` vs `3300`) (`[11851, 11851]` MiB, saves `370 MiB`); `128K np1` `q8_0` saving was `328 MiB` in Rung 3 (`11853 vs 12181` MiB). `q8_0` rejected.
- **Gap 3 `3,188`-tok code-edit refactor (`MEASURED`):** All runs used the `qwen3-6-35b-a3b-mtp-gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` target path; single-run order caveat (`GAP` for interleaved confirmation). `parity=equal` across all; baseline `72.90 / eff 41.50` -> `ngram-mod` `125.68 / eff 55.56` (`59.23%` acceptance) -> `MTP nmax=8 + --no-spec-draft-backend-sampling` `144.68 / eff 53.00` (`94.54%`, zero CPU-sampler warning); intermediate MTP `nmax=2/4/8` without the flag emitted CPU-sampler warnings. Shipped config keeps `--spec-type ngram-mod` and MTP/dflash OFF.
- **Gap 4 `n=3` interleaved CUDA graphs + `GGML_CUDA_GRAPH_DEBUG=1` (`MEASURED`, `gapclose_results.json`):** `via_p2p_count=4`; `3,886` Qwen / `5,248` Muse debug lines with env unset vs `0` when `=1` (proves capture on `sm_75`); throughput within `±1.1%` (Qwen `74.68 vs 73.89`, Muse `14.46 vs 14.60`); `parity=equal`; keep `GGML_CUDA_DISABLE_GRAPHS` unset.
- **Shipped config (`DOCUMENTED`):** Only Qwen3.6's exact `llamacpp-t4-7635c1fd` engine-ID override enables `NCCL_P2P_LEVEL=SYS` + `NCCL_SHM_DISABLE=1`; no engine-wide, Muse, or `b13710` env, no `NCCL_DEBUG`; keep `kv_type=f16`, `recommended_n_ctx=32768`, `GGML_CUDA_DISABLE_GRAPHS` unset, `--spec-type ngram-mod`, draft-mtp/dflash OFF, Muse `status=candidate`.

---

## 2026-12-29 — T4x2-kaggle-engine v0 (M0–M3 Live 2×T4 Receipts)

- **External Strata `Compact` bar (`DOCUMENTED`, OptMem #94-#97):** `66.09 tok/s` med256 with MTP `N=2.257`, `~29.3 tok/s` plain-decode equivalent (`DERIVED`), `486.4 tok/s` `pp1024`.
- **M1 live physics (`MEASURED`, `t4x2-kaggle-engine/bench/m1_physics_receipt.json`):** `539.94 GB/s` dual pure-read; `530.80 GB/s` graphed `TP=2`; PHB AR `6.68/8.30 us` and `6.93/9.06 us`; cold stream `10.67-11.51 GB/s` with `2.41 ms` exposed; `0.0` dp4a/WMMA error; `0` spills; `sm_75` ELF; DONTNEED gate `624.8-921.2 MiB/s` with `oom_kill=0`.
- **M2 Qwen3.6 live `n=3` A/B/A (`MEASURED`, `t4x2-kaggle-engine/bench/m2_qwen36_receipt.json`):** `Full`: `70.41 tg_suite`, `1377.59 pp1024`, `3/3 64/64` parity `max_lp<=3.56e-5`, `11,077 MiB/GPU`; `20 GiB Cap`: `49.97 tg_suite` = `2.45x` stock `20.43` (`DERIVED`) / `99.0%` PCIe roof (`DERIVED`), `392.66 pp1024` = `3.31x` stock `118.52` (`DERIVED`), `97.43%` hit, `cpu_experts=0`, `7,231 MiB/GPU`, `0.0` 2nd-pass determinism; cross-mode `-sm layer` vs `-sm tensor` difference noted (`GAP` for unified root cause); `0/0 MiB` teardown.
- **M3 NemoChonk-95B IQ2_S live `n=3` steady-state (`MEASURED`, `t4x2-kaggle-engine/bench/m3_nemochonk_receipt.json`):** `Full`: `33.89 tg_suite` = `6.41x` stock `5.29` (`DERIVED`) / `1.16x` Strata plain `~29.3` (`DERIVED`), `175.56 pp1024` = `37.75x` stock `4.65` (`DERIVED`), `128.74 pp256`, `99.48%` hit `[99.10%, 99.58%]`, `cpu_experts=0`, `io_read_bytes_delta=0`, `[13311, 12319] MiB`, `0/0` teardown; `20 GiB Cap`: `33.23 tg_suite` = `6.28x` stock (`DERIVED`), `160.09 pp1024` = `34.43x` stock (`DERIVED`), `115.95 pp256`, `98.08%` hit `[97.02%, 98.40%]`, `3/3 64/64` exact parity `max_abs<=0.0964`, `all_deterministic=true`, `[9431, 8531] MiB`, `0/0` teardown.
- **Ledger rows appended to `kaggle_reliability.csv` (`DOCUMENTED`):**

```csv
2026-12-29T20:24:43+05:30,EU-peak,T4x2,interactive,na,false,na,M1 MEASURED 539.94 GB/s dual pure-read 530.80 GB/s graphed TP=2 PHB AR 6.68/8.30+6.93/9.06 us cold stream 10.67-11.51 GB/s exposed 2.41 ms dp4a/WMMA err 0.0 spills 0 sm_75 ELF DONTNEED 624.8-921.2 MiB/s oom_kill=0
2026-12-29T20:24:43+05:30,EU-peak,T4x2,interactive,na,false,na,M2 Qwen3.6 n=3 A/B/A MEASURED Full 70.41 tg_suite 1377.59 pp1024 3/3 64/64 parity max_lp<=3.56e-5 11077 MiB/GPU; Cap20 49.97 tg_suite 2.45x stock 20.43 DERIVED 99.0% PCIe roof DERIVED 392.66 pp1024 3.31x stock 118.52 DERIVED 97.43% hit cpu_experts=0 7231 MiB/GPU 0.0 determinism teardown 0/0 MiB
2026-12-29T20:24:43+05:30,EU-peak,T4x2,interactive,na,false,na,M3 NemoChonk-95B IQ2_S n=3 steady-state MEASURED Full 33.89 tg_suite 6.41x stock 5.29 DERIVED 1.16x Strata plain 29.3 DERIVED 175.56 pp1024 37.75x stock 4.65 DERIVED 128.74 pp256 99.48% hit [99.10% 99.58%] cpu_experts=0 io_read_bytes_delta=0 [13311 12319] MiB 0/0 teardown; Cap20 33.23 tg_suite 6.28x stock DERIVED 160.09 pp1024 34.43x stock DERIVED 115.95 pp256 98.08% hit [97.02% 98.40%] 3/3 64/64 parity max_abs<=0.0964 all_deterministic=true [9431 8531] MiB 0/0 teardown
```

---

## 2026-12-30 — T4x2-kaggle-engine v1 (Phase 0.5b + Runs 1–4 Live 2×T4 Receipts & Quota-Cap IMPOSSIBLE.md)

- **Phase 0.5b Run 1a (`MEASURED`, `t4x2-kaggle-engine/bench/run1a_phase05b_spike_receipt.json`):** fused `cache_assign` + `cuStreamWaitValue32` two-pass `TP=2` `META` graph pump on `2x Tesla T4` (`sm_75`, `PHB`, `p2p=true`): `host_call_0miss_overhead_us_per_layer = 1.924 / 4.456 / 1.160 us` (`1.950% / 4.486% / 1.244%`), median `1.924 us / 1.950%` PASS (`2/3` `ok=true`; Run 2 exceeds `2%` only), `cudaLaunchHostFunc=0`, `host_syncs_in_meta_split1=0`, `graph_reuse_events=4224`, `shards_distinct=true`, `shards_match_cpu=true`, `parity_misses=20/20`, `parity_max_abs=9.146e-04`, `parity_rel_l2=7.027e-05`, `teardown_vram_mib=[0, 0]`. Resolved Run 1 `85.64-86.04 us/layer` driver-interrupt floor (`DERIVED`).
- **Phase 1 Run 1b (`MEASURED`, `t4x2-kaggle-engine/bench/run1b_phase1_receipt.json`):** `N=32`-fd `pread` prewarm `32.8 s @ 1.039 GB/s` (`34,051,706,464 B`); `fuse.gcsfuse` `mmap` page faults bypassed warmed page cache (`351 s` unready -> local-scratch copy `149.2 s @ 0.228 GB/s`, `GAP` root cause on FUSE). Pass B `-ub 1024` vs `-ub 2048`: peak VRAM `[14157, 13067]` vs `[14493, 13387]` MiB -> `-ub 1024` locked (`ub2048` GPU0 `14493 > 13887` gate, `DERIVED`); `obs_moe` `tg_hits=111097`, `tg_misses=1165`, `sched_copy_misses=12778`, `exposed_h2d_ms=15045.416`, `sync_counter=11004`, `graph_recapture_count=15`; Pass A `nsys` `2.88%` residual (`15466.463 ms` total, `h2d_cachefill=11780.519 ms` / `76.17%`), `cudaStreamSynchronize` x`21881`, `cudaMemcpyAsync` x`55458`, `cudaGraphLaunch` x`7656`; per-layer miss histogram and Split-0 `token_embd` `us/tok` = `GAP`; `teardown_vram_mib=[0, 0]`.
- **Phase 2 Run 3 (`MEASURED`, `t4x2-kaggle-engine/bench/run3_phase2_receipt.json`):** boot-once direct-to-VRAM + cold-only DDR4 split `18.5 s` (`27.86 GB` at `100%`, `n_slots=387`, `n_hot=330`, `n_stage=48`, `n_cold=182`), `fd_gguf_count=0`, `gguf_fd_closed=1`, `rchar_delta_post_workload=0`, `gguf_post_boot_read_bytes=0`, `oom_kill_delta=0`, `pinned_mib=258.0`; peak VRAM `13511/13511` Full (`<=13887`) and `9357/9357` Cap20 (`<=9600`); `64/64` exact greedy parity x3 both cells with `max_abs_lp` `0.0496/0.1449/0.0259`; Full `pp256=170.7`, `pp1024=271.1`, `decode256=[31.94, 32.08, 31.77]`; Cap20 `pp256=120.7`, `pp1024=197.8`, `decode256=[28.72, 29.41, 29.52]`; `nsys_full` `total_gpu_ms=19846.969`, `h2d_cachefill=12378.361 ms / 62.37%`, `comm=3427.833 ms / 17.27%`, `compute=2628.247 ms / 13.24%`, `gdn_fa_norm=508.89 ms / 2.56%`, `residual_other=903.637 ms / 4.55%` (`<=5%` PASS), `nccl f32=50928`, `bf16=720`, `cudaGraphLaunch=48888`, `cudaLaunchHostFunc=0`; `teardown_vram_mib=[0, 0]`.
- **Phase 3 Run 4 (`MEASURED`, `t4x2-kaggle-engine/bench/run4_phase3_receipt.json`):** boot `17.9 s` (`n_slots=373`, `n_hot=277`, `n_stage=96`, `n_cold=235`, `cold_pool_mib=13092.07`, `hot_bank_mib=10390.09`, `used_gpu_mib=2044.88`), `gguf_fd_closed=1`, `rchar_delta_post_workload=0`, `oom_kill_delta=0`, `pinned_mib=258.0`, `sync_counter=0`, `graph_recapture_count=0`, `spilled_expert_cpu_fallback_count=0`, `hot_eviction_on_miss_count=0`, `cudaLaunchHostFunc=0`; peak VRAM `13525/13525` Full (`<=13887`) and `9307/9307` Cap20 (`<=9600`); `64/64` exact greedy parity x3 both cells (`max_abs_lp_diff_prefix64=0.056623/0.103533/0.027370`; `p2_math` EOS at 81 tok); Full `pp256=164.1`, `pp1024=258.0`, `decode256_tok_s=[34.03, 33.86, 33.46]`; Cap20 `pp256=116.4`, `pp1024=195.0`, `decode256_tok_s=[31.37, 31.49, 31.70]`; `nsys_full` `total_gpu_ms=19033.532`, `h2d_cachefill=13147.517 ms / 69.08%` (incl. `cache_fill 2912x avg 569.3 us = 1657.8 ms`), `compute=2608.162 ms / 13.70%`, `comm=1966.164 ms / 10.33%`, `gdn_fa_norm=513.399 ms / 2.70%`, `residual_other=798.290 ms / 4.19%` (`<=5%` PASS), `nccl f32=21808 avg 38.1 us`, `bf16=496 avg 2288.3 us`, `cudaGraphLaunch=20664` (`-57.7%` vs Run 3, `DERIVED`), `f32` ARs `-57.2%` vs Run 3 (`DERIVED`), `42.6 ARs/tok` (`DERIVED`), legacy paging hooks deleted (`test_check_no_legacy_paging_hooks.sh` PASS (since replaced by `tests/engine_hygiene_test.go`)). `receipt_ok=false` (machine-evaluated `kgrun qualify`: 3/9 clauses PASS — clauses 2, 5, 6 PASS; clauses 1, 3, 4, 7, 8, 9 FAIL; see `bench/run4_phase3_receipt.json` `machine_predicate_evaluation`).
- **Decision (`DOCUMENTED`):** `<= 4` live runs / `<= 2.5` GPU-hours quota cap reached -> `t4x2-kaggle-engine/IMPOSSIBLE.md` (`Status: BLOCKED_AT_4_RUN_QUOTA_CAP`, `Diagnosis: missing-check + model-ceiling`). Bottlenecks (`DERIVED`): `~27-30` cold misses/tok from static `0..276` ID order = `~30 MB/tok` PCIe Gen3 + CPU `memcpy` behind `cuStreamWaitValue32` + `cache_fill 1657.8 ms`; prefill `496x` `bf16` AR `2.2883 ms` avg = `1135.0 ms` + cold streaming + `2608.162 ms` `sm_75` compute. v2 next tries (`GAP`): router-frequency hot-set permutation/seeding, fuse `B>1` `stage_cold` to `<=28` `bf16` ARs/prefill, double-buffered cross-layer H2D prefetch, speculative decoding above `55-65 tok/s` base decode.
- **Section 4 ToS guard teardown + official Kaggle Jupyter REST shutdown (`MEASURED`):** `vm_vram_mib=[0, 0]`, `vm_llama_dmon_procs=0`, `kgrun_stop={stopped: true, vram_used_mib: [0, 0], health_down: true, stopped_proxy: true}`, `local_kgrun_procs_after_stop=0`, `GET /api/kernels -> 200` (`kernels_count: 1`), `DELETE /api/kernels/<id> -> 204`, `POST /api/shutdown -> 200`; zero Colab files touched (`DOCUMENTED`).

```csv
2026-12-30T06:35:00+05:30,EU-peak,T4x2,interactive,na,false,na,v1 Phase0.5b Run1a MEASURED fused cache_assign+cuStreamWaitValue32 two-pass 1.924us/1.950pct median PASS 2/3 ok_true runs 1.924/4.456/1.160us 1.950/4.486/1.244pct cudaLaunchHostFunc=0 host_syncs_in_meta_split1=0 graph_reuse=4224 shards_distinct=true parity_misses=20/20 parity_max_abs=9.146e-04 parity_rel_l2=7.027e-05 teardown 0/0 MiB
2026-12-30T06:35:00+05:30,EU-peak,T4x2,interactive,na,false,na,v1 Phase1 Run1b MEASURED N=32 prewarm 32.8s 1.039GB/s 34051706464B; PassB ub1024 peak [14157 13067] vs ub2048 [14493 13387] MiB ub1024 locked DERIVED obs_moe tg_hits=111097 tg_misses=1165 sched_copy_misses=12778 exposed_h2d_ms=15045.416 sync_counter=11004 graph_recapture_count=15; PassA nsys residual 2.88pct total 15466.463ms h2d_cachefill=11780.519ms 76.17pct cudaStreamSynchronize=21881 cudaMemcpyAsync=55458 cudaGraphLaunch=7656 teardown 0/0 MiB
2026-12-30T06:35:00+05:30,EU-peak,T4x2,interactive,na,false,na,v1 Phase2 Run3 MEASURED boot 18.5s n_slots=387 n_hot=330 n_stage=48 n_cold=182 fd=0 rchar_delta=0 oom_kill_delta=0 pinned=258.0MiB; Full peak 13511/13511 <=13887 parity 64/64x3 max_abs_lp 0.0496/0.1449/0.0259 pp256=170.7 pp1024=271.1 decode256=[31.94 32.08 31.77]; Cap20 peak 9357/9357 <=9600 pp256=120.7 pp1024=197.8 decode256=[28.72 29.41 29.52]; nsys residual 4.55pct total 19846.969ms h2d_cachefill=12378.361ms 62.37pct comm=3427.833ms 17.27pct compute=2628.247ms 13.24pct f32=50928 bf16=720 cudaGraphLaunch=48888 cudaLaunchHostFunc=0 teardown 0/0 MiB
2026-12-30T06:35:00+05:30,EU-peak,T4x2,interactive,na,false,na,v1 Phase3 Run4 MEASURED boot 17.9s n_slots=373 n_hot=277 n_stage=96 n_cold=235 cold_pool=13092.07MiB hot_bank=10390.09MiB used_gpu=2044.88MiB fd=0 rchar_delta=0 oom_kill_delta=0 pinned=258.0MiB; Full peak 13525/13525 <=13887 parity 64/64x3 max_abs_lp 0.056623/0.103533/0.027370 pp256=164.1 pp1024=258.0 decode256=[34.03 33.86 33.46]; Cap20 n_slots=219 n_hot=146 n_stage=73 n_cold=366 peak 9307/9307 <=9600 pp256=116.4 pp1024=195.0 decode256=[31.37 31.49 31.70]; nsys residual 4.19pct total 19033.532ms h2d_cachefill=13147.517ms 69.08pct cache_fill=2912x avg569.3us 1657.8ms compute=2608.162ms 13.70pct comm=1966.164ms 10.33pct f32=21808 bf16=496 avg2288.3us cudaGraphLaunch=20664 -57.7pct DERIVED cudaLaunchHostFunc=0 receipt_ok=false machine_evaluated 3/9 clauses PASS(2,5,6) FAIL(1,3,4,7,8,9) clause9 throughput FAIL BLOCKED_AT_4_RUN_QUOTA_CAP see t4x2-kaggle-engine/IMPOSSIBLE.md; teardown vm_vram=[0 0] procs=0 GET_kernels=200 DELETE=204 shutdown=200
```

---

## 2026-12-30 — `T4x2-kaggle-engine` v2 Phase A Partial Session (Wrap-Up Note)

- **Build cache persistence (`MEASURED`):** clean base `llama.cpp @ 7635c1fd` `sm_75` binary + incremental `build/` object cache persisted to private Kaggle dataset `zainzulu/t4x2-llamacpp-7635c1fd-sm75` via `t4x2-kaggle-engine/scripts/persist_build_dataset.sh`: `140,915,470` B gzip, SHA-256 `d7541d859310f67b86144a3516671eab65d2d5bf65a0763ad9632b8986f98d2a`, `436` files, `isPrivate: true` submitted and create accepted; post-upload status/view APIs returned `403` (token scope / processing), so resulting visibility is `GAP`.
- **Scope completion (`DOCUMENTED` / `GAP`):** Phase A 0-GPU forensic instrumentation, `A1..A5` Round 5 convergence, analyzer, and 199-target cold + 125-step incremental VM build completed; live forensic router-skew capture, decision gate, and Phase B were not executed in this partial session (`GAP`, wrap-up deferred). Three CUDA-only patch bugs were caught at VM compile time because the local laptop lacks `nvcc` (`MEASURED`; details in `GRIEVANCES.md`). No new throughput numbers recorded.

```csv
2026-12-30T18:30:00+05:30,EU-peak,T4x2,interactive,na,false,na,v2 Phase A partial wrap-up MEASURED clean base 7635c1fd sm75 binary plus incremental build cache persisted to zainzulu/t4x2-llamacpp-7635c1fd-sm75 140915470B gzip sha256 d7541d859310f67b86144a3516671eab65d2d5bf65a0763ad9632b8986f98d2a 436 files isPrivate=true submitted create accepted 403 post-upload status scope/processing visibility GAP; Phase A 0-GPU forensics A1..A5 R5 analyzer 199-target cold plus 125-step incremental build MEASURED; live forensic router-skew capture and Phase B GAP wrap-up deferred; no new throughput numbers
```

---

## 2026-12-30 — PR-3 Live T4x2 Gate (kgrun-vm parity + Check B `GAP`)

- **Check A upload (`MEASURED`):** Jupyter REST `PUT /api/contents` staged the gzipped `kgrun-vm` (2,162,034 B) in ~2.1 s (HTTP 201) with remote SHA-256 match; 32 KiB JWS chunks need ~90 sequential round-trips and were abandoned mid-run (>180 s). `internal/supervisor/vmbin.go` now tries REST first and falls back to 262144 B JWS chunks; cached-stage SHA check skips re-upload.
- **Prewarm parity (`MEASURED`):** staged Go `prewarm` vs Python `PrewarmScript` on the same VM: identical headroom-skip (34 GB GGUF, zero pread), cold-stream (512 MiB sparse file fully read, 32 workers/fds), and resident-skip (16/16 pages) behavior. `PrewarmScript` deleted from `supervisor.go` and the `prewarm.py` fallback removed from `supervisor.sh` only after this pass.
- **Probe parity (`MEASURED`):** `probe-sys` returned non-zero `rlimit_memlock_bytes` (8 MiB) and input seq/rand rates; the lean 20-line inline CUDA-only `ctypes` probe returned the full 2x2 P2P matrix and 4096 MiB pinned max on the live VM.
- **Check B decision (`GAP`):** `gcc` and `libcudart` are present on the VM, but the 20-line inline CUDA-only `ctypes` probe is already verified live with 0 `.py` files on disk and zero CMake/gcc coupling, so the C99 `cuda_probe.c` helper is skipped (`GAP` / skipped C99 helper in favor of 20-line inline CUDA-only `ctypes`). `maxInlinePyLines` enforcement tightened to <= 25 in `tests/guardrails_hygiene_test.go`.
- **Build-cache dataset (`GAP`):** `zainzulu/t4x2-llamacpp-7635c1fd-sm75` still not mounted on the fresh VM; archive name/SHA-256 unconfirmed live, config unchanged, `persist_build_dataset.sh` kept.

---

## 2027-01-02 — S5 Live T4x2 Verification on PR #78 (`b4e095c`, impl-7)

- **Cold start (`MEASURED`):** `kgrun up` total_ms=51041 (ensure_kernel 797ms; stage_vm_bin 5008ms; supervisor_start 44392ms incl. prewarm 26915ms; stage 2289ms; launch_to_ready 13528ms; v1_models_ready 820ms); VRAM [0,0]->[11095,11095] MiB; model `qwen3.6-35b-a3b-ud-q4km` on engine `llamacpp-t4-7635c1fd`; anonymous smoke 0.70s (12 prompt tok / 1 completion tok); open-pipe `kgrun logs` returned exit 0 in 1.6s (no hang).
- **Stop teardown (`MEASURED`):** VRAM back to [0,0] MiB; `kernels_deleted=1`, `kernels_remaining=0`; follow-up REST probes on the dying server: GET /api/kernels -> 404 and POST /api/shutdown -> 404 (both classified `jws.ErrSessionExpired` by `jws.apiCall` via `secreturl.IsSessionExpired`), GET -> timeout. `teardownJupyter` in `cmd/kgrun/stop_verify.go` initially reported exit=1 stopped=false server_shutdown=false error="kaggle session expired" despite successful teardown — the R4 fix (fail-closed `isShutdownDrop` + one `ListKernels` confirmation probe in `teardownJupyter`; `jws.ShutdownServer` left truthful) closes this — R4 landed in PR #78 (`d08511a`).
