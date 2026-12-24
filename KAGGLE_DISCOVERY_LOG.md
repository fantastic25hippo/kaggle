# Kaggle `T4 x2` & `TPU v5e-8` Discovery Log (`2026-12-23`)

> **Status:** Preliminary baseline + Test 1/Test 3/Batch Control #1 complete (`0` Colab CU spent; `0` files touched in `fantastic25hippo/colab`).  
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
  - Plain `&` in `kaggle/bootstrap.sh` caused IPython `!curl ... | bash` exit to kill `llama-server` (`health: 500`).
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
  - Explicit target `cwd` contract for Kaggle-backed Pi subagents (`t3_project_list` + `target.projectId` + `Working directory (cwd): <TARGET_DIR>` in `delegate_task.task`, avoiding `/home/sahil/.t3/scratch`; raw `pi` CLI uses `(cd "$TARGET_DIR" && ...)` since `pi` has no `--cwd` flag).
  - Read-only OptMem inside Pi subagents (`OPTMEM_RO=1 OPTMEM_SUBAGENT=1 optmem --read-only --cwd <TARGET_DIR> wake|status|recall|zoom`; subagent `note`/`nap`/`sync`/`forget` banned; main orchestrator owns writes).
  - Local `/tmp/kgrun.log` (UTC RFC3339 lifecycle, scrubbed errno/errors) and remote `/tmp/kgrun/llama-server.log` (`event=startup`, `event=vram_snapshot`, `tok/s`/LCP, `event=ready`) telemetry; private Kaggle Dataset fast-startup docs in `docs/pi-t3-workflow.md`.
  - Q1 decision gate (`Sat 2026-12-26 05:30 IST`) and ToS §4.3 boundaries remain intact; zero files changed in `fantastic25hippo/colab` and defaults untouched.

---

## 7. Remaining Probes & Reliability Ledger
1. ~~**Test 1**~~ — **DONE** (`RATE_LIMIT_SHIELD_ONLY`, see §5).
2. ~~**Test 2**~~ — **DONE** (PASS, see §3.2). **Test 2b (Optional):** repeat Test 2 with a quantized `<= 14B` Milestone 2 I2V checkpoint (e.g., `Wan2.2-Animate-2-14B` INT4/FP16).
3. ~~**Test 3**~~ — **DONE** (Kaggle-side and local sha256 verified).
4. **Remaining sampling through Sat 2026-12-26 05:30 IST:** `8` interactive and `2` headless batch slots.

### `kaggle_reliability.csv`
```csv
ts_ist,window,accel,mode,assign_sec,censored,alive_30m,notes
2026-12-23T23:00:00+05:30,US-peak,T4x2,interactive,TBD,false,true,hw profile + HF Xet 335-745MB/s (173.39 MiB/s wall) + SDXL Test 2 PASS (2.161x replicas, 0.003% split)
2026-12-24T00:16:00+05:30,US-peak,T4x2,batch_save_run_all,780,false,na,Test 1 cold /kaggle/input 169.52 MiB/s (28.89s, VmHWM 0.637 GiB, RATE_LIMIT_SHIELD_ONLY) + Test 3 manifest PASS
```
