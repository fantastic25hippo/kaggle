# `T4x2-kaggle-engine` — Locked Milestone 0 Design Specification

**Status:** Milestone 0 design lock (falsifiable contract for M1–M3).  
**Branch/worktree:** `wt/m0-arch-audit` (from `feat/t4x2-kaggle-engine-v0`).  
**Evidence labels:** `MEASURED` (live hardware/oracle/source-byte receipt), `DOCUMENTED` (upstream/README/config), `DERIVED` (computed from receipts), `ESTIMATE` (model/planning assumption), `GAP` (unobserved or unverified). Every quantitative claim below carries a label.

---

## 1. Locked Base-Engine Decision (Naive Clean-Sheet Falsified)

### 1.1 Decision

`T4x2-kaggle-engine` is a **modular hybrid** under `t4x2-kaggle-engine/`:

1. **Pillar 0 `obs/`:** 100% clean-sheet, fail-loud observability/profiling contract (§4).
2. **`runtime/`:** 100% clean-sheet, model-agnostic host/GPU runtime: parallel zero-disk-write GGUF loader, capacity planner, tiered dual-GPU VRAM/RAM expert cache, pinned staging ring, async H2D streaming into pre-allocated GPU scratch, boot-probed P2P transport, TP/EP/PP execution regime selection, and CUDA-graph capture policy.
3. **`models/`:** clean-sheet metadata-driven plug-ins (`ArchDescriptor` ABI, §5) for `qwen35moe`, `nemochonk`, and `generic_moe`.
4. **Compute/quant/tokenizer core:** pinned upstream `ggml`/`llama.cpp` (`7635c1fd`+) `sm_75` CUDA/CPU kernels, GGUF metadata/tensor reader, quant formats, tokenizer, and reference graph semantics, connected through a **small surgical hook patch** (`patches/ggml_t4x2_hooks.patch`) for custom weight residency/streaming, graph capture, TP/EP collectives, and per-layer taps.

The clean-sheet runtime owns **policy, placement, streaming, transport, scheduling, and observability**; upstream `ggml` owns **numerically exact quant dequant/dot kernels and graph-building primitives** so parity is not re-derived by hand.

### 1.2 Why naive clean-sheet C++/CUDA was falsified

- **Quant breadth:** The two target GGUFs span **13 standard GGML quant types** [`MEASURED`: `/tmp/qwen36_gguf_audit.json` + `/tmp/nemochonk_iq2s_gguf_audit.md`]:
  - Qwen3.6 UD-Q4_K_M: `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `F32` [`MEASURED`: header histogram].
  - NemoChonk IQ2_S: `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `Q4_K`, `Q8_0`, `BF16`, `F32` [`MEASURED`: 1048-tensor header; 11 standard types].
  - Union = **13 types** (`Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `F32`, `BF16`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`) [`DERIVED`]. A 5–8k LOC clean-sheet engine would have to implement all 13 bit-exact dequant/dot paths plus GPU prefill/decode variants.
- **Architecture and exact-math breadth:** Qwen3.6 `qwen35moe` requires 30 Gated DeltaNet layers (conv1d k=4 + SiLU, L2 norm, `beta`/`softplus(alpha)*ssm_a` gate, 32 v-heads × 128×128 FP32 state, `gated-delta-net` scalar AR fallback on `sm_75`) plus 10 GQA full-attention layers with partial mRoPE and sigmoid output gate [`MEASURED`: `/tmp/m0_arch_audit.md` §2]. NemoChonk `nemochonk` requires 40 blocks mixing 32 GDP layers (fused `18528`-wide Q/K/V/gate/decay/beta, conv1d k=4 + SiLU, `exp(clamp(-exp(A_log)*softplus(...)))` decay, 3 Householder updates over `S[24][64][128]`), 8 DSA layers (MQA, no RoPE, 4-head lightning indexer, `relu` score, deterministic top-2048, sparse causal attention), 28 latent MoE layers + 4 dense FFN layers, 3-way wide residual/hyper-connections (`hc_*`), `relu(16*tanh(x/16))^2` activation, and optional FWHT128 repacking [`MEASURED`: `/tmp/m0_arch_audit.md` §1, `/tmp/nemochonk_iq2s_gguf_audit.md`].
- **Parity bar:** `100%` greedy token parity on both models is a bit-exactness contract: quant block dot order/accumulation, exp/tanh/softplus math, reduction order, router top-k tie-breaks, indexer top-2048 ordering, attention block ordering, and KV/GDN state layout must match the reference oracle [`DERIVED` from audit]. A clean-sheet engine cannot credibly hit that bar within M1–M3; it would duplicate upstream's tested kernel semantics and multiply divergence risk [`DERIVED`].
- **Upstream support exists:** NemoChonk IQ2_S is standard GGUF v3 (`nemochonk`, 40 blocks, `hyper_connection.count=3`, 11 standard types) supported by upstream PR #35028; Qwen3.6 `qwen35moe` is supported by upstream `LLM_ARCH_QWEN35MOE` [`MEASURED`: `/tmp/nemochonk_iq2s_gguf_audit.md` §1; `DOCUMENTED`: llama.cpp `src/models/nemochonk.cpp`, `src/models/qwen35moe.cpp`].

### 1.3 Why stock `llama.cpp b13743` alone fails on Kaggle `2×T4`

- **NemoChonk TP rejection:** live M0-5 with `llama-server 7635c1fd` (`b13743`) rejected `-sm tensor` with **`LLAMA_SPLIT_MODE_TENSOR not implemented for architecture 'nemochonk'`** [`MEASURED`: `/tmp/opencode/m0_5_report.txt`].
- **Layer split wastes GPU1:** default `-sm layer` placed `13,113 MiB` on GPU0 and only `9,019 MiB` on GPU1 (observed maxima), leaving ~`5.9 GiB` of GPU1 VRAM unused relative to GPU0's load [`MEASURED` M0-5; `DERIVED` ~5.9 GiB imbalance]. GPU1 is not leveraged as a hot-expert pool.
- **Naive 4-vCPU AVX2 spillover is catastrophic:** with 10 expert blocks CPU-offloaded, `NemoChonk-95B IQ2_S` measured **`5.29 tok/s` decode / `4.65 tok/s` prefill** (p3; p1/p2 5.21/4.28 decode, 11.39/3.25 prefill) [`MEASURED` M0-5], versus the dual-HBM weight-bandwidth ceiling of **`179.22 tok/s`** at `3.0964 GB/token` active read and `554.93 GB/s` dual GDDR6 [`DERIVED`: `/tmp/nemochonk_iq2s_gguf_audit.md` §5]. CPU matvec is ~30× below the roof; spilled experts must stream from RAM to GPU scratch over PCIe, never run on the 4 vCPUs.
- **Qwen3.6 stock baseline works but is not the engine:** M0-4 measured Qwen3.6 `-sm tensor` at `10,815+10,815 MiB` peak, `62.61–70.76 tok/s` decode, `21.72–132.71 tok/s` prefill on the three short oracle prompts [`MEASURED` M0-4]. It serves as the oracle/reference, not as the capacity/streaming engine.

**Locked verdict:** do not build a clean-sheet compute core; build the clean-sheet runtime/observability model-agnostic layer over pinned upstream `ggml`/`llama.cpp` with a minimal hook patch [`DERIVED`].

---

## 2. 4-Cell Capacity Fit Budget Table

### 2.1 Fixed hardware/budget constraints

- Physical VRAM: `15,360 MiB`/GPU, `30,720 MiB` total [`MEASURED`: docs/t4x2-hardware.md §1].
- Full `2×T4` experimental envelope: **`<= 14,000 MiB`/GPU** (`28,000 MiB` total) [`DOCUMENTED` configs/hardware/t4x2.json]; safety headroom below `15,360 MiB` is **`1,360 MiB`/GPU = `1.328 GiB`/GPU** (`>= 1.0 GiB`/GPU) [`DERIVED`].
- Artificial `20 GiB` cap: **`<= 10,000 MiB`/GPU** (`20,000 MiB` total); safety headroom below `15,360 MiB` is **`5,360 MiB`/GPU = `5.234 GiB`/GPU** (`>= 1.0 GiB`/GPU) [`DERIVED`].
- Host cgroup ceiling: **`30.0 GiB` (`32,212,254,720 B`)** [`MEASURED` docs/t4x2-hardware.md §4; `memory.max`]. Mandatory host-RAM gate in every cell: `memory.max - peak accounted host RAM >= 3.0 GiB` [`DERIVED` requirement].
- Pinned host cap: `cuda_pinned_max_mib = 4,096 MiB`; `rlimit_memlock = 8 MiB` [`MEASURED` docs/t4x2-hardware.md §4].

### 2.2 Locked pinned staging ring and file-cache rule

- **Default pinned staging ring: `1,024–1,536 MiB`** (`1.0–1.5 GiB`), sized from model plan and `batch`/prefill window; **hard runtime assertion: ring bytes `<= 3,072 MiB` (`3.0 GiB`)**. **`3.5 GiB` is NEVER allowed** [`DERIVED` design lock; lemma: stays well under `4,096 MiB` pinned cap with room for CUDA/runtime pinned buffers].
- During parallel GGUF load, call **`posix_fadvise(fd, off, len, POSIX_FADV_DONTNEED)` per loaded chunk** after copying into the planned destination/RAM cache so clean `fuse.gcsfuse` pages are not retained as cgroup page cache [`DERIVED` design lock]. This keeps `NemoChonk @ 20 GiB cap` host RAM at **`~11.7–13.0 GiB` including the `1.50 GiB` `token_embd` (host-resident) and the `1.0–1.5 GiB` pinned ring**, leaving `>= 17 GiB` cgroup headroom (well above the `3.0 GiB` minimum) [`DERIVED` from `/tmp/nemochonk_iq2s_gguf_audit.md` §6; size estimate `~11.7–13.0 GiB` is `ESTIMATE` bounded by `MEASURED` tensor bytes].

### 2.3 The four cells

Conventions: weights are `MEASURED` byte sums; `token_embd` is host-resident for NemoChonk per GGUF/upstream policy (Qwen3.6 may keep embedding/head on GPU under full VRAM and spill by policy under cap). "Peak VRAM" is per-GPU max; "Host RAM" includes weights, pinned ring, and runtime/KV/state/process overhead; all rows must pass both the per-GPU VRAM bar and `>=3.0 GiB` cgroup headroom.

| Cell | Model weights (`MEASURED`/`DERIVED`) | Planned GPU residency | Planned host residency (weights + ring + runtime) | Peak VRAM / GPU | Safety headroom below 15,360 MiB/GPU | Cgroup RAM peak / 30.0 GiB ceiling | Cgroup headroom | Gate |
|---|---|---|---|---|---|---|---|---|
| **Qwen3.6 — Full 2×T4 28 GiB** | `22,123,538,944 B` tensor bytes (`20.61 GiB`); routed experts `19,568,525,312 B` (`18.22 GiB`) [`MEASURED` `/tmp/qwen36_gguf_audit.json`] | 100% GPU, balanced TP=2 (`<= 14,000 MiB`/GPU); measured stock `-sm tensor` peak `10,815 MiB`/GPU (`21,630 MiB` total) [`MEASURED` M0-4] | `~0 GiB` weights; ring optional `0–1.0 GiB` only if streaming benchmark requested; host runtime `~2–3 GiB` [`ESTIMATE`] | **`10,815 MiB`/GPU** (M0-4 measured) | **`4,545 MiB`/GPU** (`4.44 GiB`) vs physical; **`3,185 MiB`/GPU** (`3.11 GiB`) below 14,000 bar [`DERIVED`] | `~3–4 GiB` incl. ring [`ESTIMATE`] | **`~26–27 GiB`** | **PASS** |
| **Qwen3.6 — Artificial 20 GiB cap** | same `20.61 GiB`; forced test policy: **40% routed-expert spill** (`~7.86 GB = 7.33 GiB` host) [`DERIVED` test policy] | Remainder `~14.26 GB = 13.60 GB` weights + runtime across 2 GPUs, planned `<= 10,000 MiB`/GPU [`ESTIMATE`/`DERIVED`] | Spilled experts `~7.33 GiB` + pinned ring `1.0–1.5 GiB` + runtime `~2–3 GiB` = **`~10.3–11.8 GiB`** [`ESTIMATE`] | target **`<= 10,000 MiB`/GPU**; planning guard `~7.5–9.5 GiB`/GPU [`ESTIMATE`] | **`>= 5,360 MiB`/GPU** (`5.23 GiB`) vs physical [`DERIVED`] | `~10.3–11.8 GiB` | **`~18–19.7 GiB`** (`>= 3.0 GiB`) [`DERIVED`] | **PASS** |
| **NemoChonk IQ2_S — Full 2×T4 28 GiB** | file `34,051,706,464 B` (`31.71 GiB`); tensor sum `34,032,454,204 B`; GPU weight set excl. embedding `32,421,841,468 B` (`30.195 GiB`); `token_embd` `1.50 GiB` (BF16) [`MEASURED` `/tmp/nemochonk_iq2s_gguf_audit.md`] | Plan `<= 14,000 MiB`/GPU; spill `>= 2.85 GiB` of weight set (upstream policy spilled `2.195 GiB` vs `28.0 GiB`) to host; EP=2 balances hot experts across both GPUs [`DERIVED`] | Spilled weights `~2.85–3.0 GiB` + `token_embd 1.50 GiB` + pinned ring `1.0–1.5 GiB` + runtime `~2–3 GiB` = **`~6.4–9.0 GiB`** [`ESTIMATE`] | target **`<= 14,000 MiB`/GPU**; planning guard `~13.0–13.9 GiB`/GPU [`ESTIMATE`] | **`>= 1,360 MiB`/GPU** (`1.328 GiB`) vs physical [`DERIVED`] | `~6.4–9.0 GiB` | **`~21–23.6 GiB`** (`>= 3.0 GiB`) [`DERIVED`] | **PASS** |
| **NemoChonk IQ2_S — Artificial 20 GiB cap** | same `30.195 GiB` GPU weight set + `1.50 GiB` embedding [`MEASURED`] | Plan `<= 10,000 MiB`/GPU; spill `~10.20 GiB` weight set (total host weights `~11.70 GiB` incl. embedding) [`DERIVED` from audit §6] | Host weights **`~11.70 GiB`** (`10.20 GiB` spilled + `1.50 GiB` embedding) + ring `1.0–1.5 GiB` + runtime `~1–2 GiB` = **`~11.7–13.0 GiB`** [`ESTIMATE` guarded by `DERIVED` bytes] | target **`<= 10,000 MiB`/GPU**; planning guard `~9.2–9.9 GiB`/GPU [`ESTIMATE`] | **`>= 5,360 MiB`/GPU** (`5.23 GiB`) vs physical [`DERIVED`] | **`~11.7–13.0 GiB`** | **`~17.0–18.3 GiB`** (`>= 3.0 GiB`) [`DERIVED`] | **PASS** |

**Four-cell proof summary [`DERIVED`]:** every cell keeps `>= 1.0 GiB`/GPU below physical `15,360 MiB` (full cells at `<= 14,000 MiB`/GPU → `1.328 GiB` min; capped cells at `<= 10,000 MiB`/GPU → `5.234 GiB` min) and `>= 3.0 GiB` cgroup RAM headroom below `30.0 GiB` (`memory.max = 32,212,254,720 B`). The M0-5 stock `-sm layer` split (`13,113`/`9,019 MiB`) failed balance but not the `14,000` bar; the new planner fixes balance via TP=2 + EP=2 and enforces the ring/fadvise rule.

---

## 3. Zero-Disk-Write Sharding & Parallelism Regime Matrix

### 3.1 Load-time sharding (all regimes)

- Read the GGUF directly from `/kaggle/input` (`fuse.gcsfuse`) or staged VM file; **never** copy weights to `/tmp` or `/kaggle/working` (sequential `/tmp` write is only `0.22 GB/s`, vs parallel read below) [`MEASURED` docs/t4x2-hardware.md §4].
- Parallel load uses **`N = 16–32` separate per-worker `open()` fds** (one fd per worker; never shared-fd `pread`, which hangs/stalls on `fuse.gcsfuse`) [`MEASURED`: `985–1,032 MiB/s` cold parallel at `N=32` vs `282.07 MiB/s` single-fd; shared-fd hangs; `posix_fadvise(WILLNEED)` is a no-op].
- Loader partitions tensors by byte ranges into host cache/ring/GPU buffers, computes a global plan first, then runs per-worker range reads with per-chunk `posix_fadvise(POSIX_FADV_DONTNEED)` [`DERIVED`].
- Zero weight writes to `/tmp`: only small binaries/metadata may stage there; all shard/index state is in RAM or recomputed from GGUF metadata [`DERIVED`].

### 3.2 Parallelism regime matrix

| Regime | Condition (boot probe / batch) | Parallelism & transport | Expert placement / cache policy | CUDA graph / attention path |
|---|---|---|---|---|
| **A. Decode, P2P-present** | `batch == 1` and `p2p_matrix == true` | **Graphed Megatron `TP=2`** across GPU0/GPU1; `<= 2` direct-P2P AllReduces per layer at **`6.27 µs`** (`NCCL_P2P_LEVEL=SYS`, `NCCL_SHM_DISABLE=1`) [`MEASURED` direct-P2P 4 KiB; `DERIVED` budget]; **`EP=2`** hot expert residency across both GPUs | Dual-GPU hot expert pool; rejected/streamed cold experts via pinned ring into pre-allocated GPU scratch; unlocks **`554.93 GB/s` dual GDDR6** vs `277.4 GB/s` solo [`MEASURED`/`DERIVED`] | Graph capture on decode; **enables `TP=2`/`EP=2` for `nemochonk`** (fixes `LLAMA_SPLIT_MODE_TENSOR not implemented`) |
| **B. Prefill / large batch** | `M > 8` tokens (or any prefill batch) | Compute-bound FP16 Tensor Core `hmma` (`FP32` accum); TP=2 when P2P true, otherwise PP=2/SHM-safe; final-token-only `lm_head` | **Layer-major cold-expert H2D amortization** into pre-allocated double-buffered GPU scratch; resident experts stay hot; no per-block host barriers | Prefill graph smashed/large-ubatch; **HARD BAN `GROUPED_DP4A`/`PP_DP4A` prefill and BF16 TC/`is_bf16_supported()`** (returns `true` on `sm_75` despite no BF16 TC) [`MEASURED` docs/t4x2-hardware.md §1] |
| **C. P2P absent** | `p2p_matrix == false` (boot-probed; matrix varies per VM) | **SHM-safe mode**: NCCL SHM (`~32.45 µs`/4 KiB round [`MEASURED`]) or **coarse 2-stage `PP`** (GPU0 layers 0..N/2, GPU1 N/2..N; `16–256 MiB` handoffs `1.73–27.18 ms` [`MEASURED`]) | Same tiered cache; no direct-P2P AllReduce assumption; EP hot pools still usable independently per GPU | Graph capture per stage; avoid fine-grained DP4A fallback |
| **D. Batched decode / `B >= 2`** | `B >= 2` even if P2P true | **Coarse 2-stage `PP` or SHM-safe TP** (no fine-grain direct-P2P dependency); batch coalesces MoE/GEMM work | Layer-major/grouped expert H2D amortization across batch; ring budget stays `1,024–1,536 MiB` (`<=3,072 MiB` assert) | Fused graph per stage; final-token-only `lm_head` |

**Hard bans (all regimes):**
1. Zero host `cudaEventSynchronize` barriers on the 100%-resident hit path [`DERIVED` from Strata L6/perf rules].
2. Zero GPU spin-polling on host-mapped mailboxes (Strata L6) [`DERIVED`].
3. Zero 4-vCPU AVX2 matvec fallback for spilled experts; always H2D-stream to GPU scratch over PCIe (`12.34 GB/s` pinned H2D) [`MEASURED` docs/t4x2-hardware.md §3; `DERIVED`].
4. Zero tiny per-block subgraph islands around host barriers (Strata W2_2); prefill uses layer-major amortized transfers, decode uses full graphed step [`DERIVED`].
5. Do not borrow/evict hot VRAM slots for cold-expert staging (Strata L7); cold staging always targets **pre-allocated double-buffered GPU scratch** so hot residency is not perturbed [`DERIVED`].
6. Never write weights to `/tmp`; never use shared-fd `pread`; never exceed `3,072 MiB` pinned ring; never gate dtype on `is_bf16_supported()`.

---

## 4. Pillar 0 `obs/` Contract & `ncu`-Free 3-Layer Profiling Protocol

### 4.1 Fail-loud CLI/env schema

- CLI flags: `--obs-dir <dir>` (default disabled unless profiling requested), `--obs-jsonl <path>`, `--dump-layer <layer_id[,layer_id...]>`, `--profile <off|step|full>`, `--model <path>`, `--cap-vram-mib <total>` (e.g. `20000` for 20 GiB cap), `--ring-mib <1024..3072>`, `--p2p <auto|on|off>`, `--parity-oracle <json>`.
- Env: `T4X2_OBS_DIR`, `T4X2_OBS_LEVEL`, `T4X2_RING_MIB`, `T4X2_VRAM_CAP_MIB`, `T4X2_P2P_MODE`, `T4X2_DUMP_LAYER`.
- **Fail-loud rules:** unknown flag/env, invalid range (`ring_mib > 3072`, `cap_vram_mib` below model minimum, missing `obs-dir` when `--profile` or `--dump-layer` set), probe failure, or non-finite tensor in dump → immediate non-zero exit and JSONL `error` event; never silently degrade [`DERIVED` contract].

### 4.2 Boot preflight probes (always logged in `boot` event)

- `cudaDeviceGetAttribute`/`cudaDeviceCanAccessPeer` → **`p2p_matrix`** (observed variants include `[[true,true],[true,true]]`, `[[true,false],[false,true]]`, `[[false,false],[false,false]]`) [`MEASURED` docs/t4x2-hardware.md §3].
- ECC mode, free/total VRAM per GPU, driver/CUDA version, architecture `sm_75`, UUID/PCI bus, `cudaMemGetInfo` before/after.
- Cgroup reads: `memory.max`, `memory.current`, `memory.peak` (where available), `memory.events` (oom/oom_kill) [`MEASURED` receipts].
- `getrlimit(RLIMIT_MEMLOCK)` (observed `8,388,608 B`), CUDA pinned cap probe (`4,096 MiB`), ring allocation probe and hard assertion `ring_mib <= 3072` [`MEASURED` docs/t4x2-hardware.md §4].
- Disk/mount identity for model path (`/kaggle/input` vs VM path) and `/tmp` write-avoidance assertion.

### 4.3 JSONL event schemas (one JSON object per line, monotonic `ts_ns`, `run_id`, `schema_version`)

1. **`boot`**: preflight probes above + env/CLI snapshot + engine git SHA + model path/size/magic/header hash.
2. **`memory_plan`**: total/per-GPU VRAM budget, host RAM budget, model tensor bytes, resident vs spilled bytes per tensor group, ring MiB, scratch MiB, KV/state buffers, planned `TP/EP/PP` regime, predicted headroom; must assert all four-cell bars at runtime.
3. **`step_profile`**: per-step phase (`pp`/`tg`), step index, token count, wall time, CUDA event waterfall (below), cache counters (below), graph replay flag, resident hot bytes, `h2d_miss_bytes`.
4. **`parity_check`**: oracle path/id, prompt/token ids, layer dump summary, top-k logprob deltas, greedy token match status, first mismatch detail.
5. **`error`**: subsystem (`obs`, `probe`, `load`, `plan`, `cuda`, `parity`, `teardown`), `CUDA_CHECK` code/name/string/source op, context fields, teardown state; process exits non-zero.

### 4.4 100%-sum CUDA-event waterfall & hit counters

- Every step records non-overlapping CUDA-event durations with a **100%-sum invariant** (`sum(buckets) == total_step_ms` within tolerance; residual goes to `other`, never dropped):
  - `trunk` (all non-expert attention/SSM/GDN/norms/router/shared),
  - `resident_experts` (hot GPU expert compute),
  - `peer_comm` (TP/EP AllReduce/P2P/pipeline handoffs),
  - `exposed_pcie_h2d` (unhidden cold-expert H2D into scratch; overlapped time is not exposed),
  - `cpu_launch_sync` (host launch/sync overhead; should be ~0 on graphed hit path),
  - `other` (everything else, including graph launch and allocator work).
- Separate **`pp` and `tg`** counters:
  - `global_hit_pct_count` = hot expert selections / total selections (`DERIVED` from routing trace),
  - `global_hit_pct_bytes` = hot selected weight bytes / total selected weight bytes,
  - `per_gpu_hit_pct` (GPU0 and GPU1 separately, reflecting EP=2 placement),
  - `h2d_miss_bytes` (actual cold-expert bytes streamed), `ring_bytes_peak`, `scratch_bytes_peak`.
- `--dump-layer` tensor tap: for requested layer boundary/tensor, emit `L2` norm, `max_abs`, `nan_count`, `inf_count`, and first 8 `fp32` values (with tensor name/shape/dtype) into `parity_check`/sidecar JSON; non-finite values fail loud [`DERIVED`].

### 4.5 Forensics and teardown guard

- Central `CUDA_CHECK(call, ctx)` macro logs `cudaGetErrorName`, `cudaGetErrorString`, call site, device, and last `step_profile` phase before aborting [`DERIVED`].
- Install `SIGTERM`/`SIGINT` handlers + `atexit` teardown: destroy graphs/streams/caches, `cudaDeviceSynchronize`, `cudaMemGetInfo`, emit final `boot`/`teardown` line and assert idle VRAM **`<= 256 MiB`/GPU** (M0-4/M0-5 both measured **`0/0 MiB` used** and `14,912 MiB` free each after SIGTERM) [`MEASURED` M0-4/M0-5 teardown; `DOCUMENTED` tolerance].

### 4.6 `ncu`-free 3-layer profiling protocol (`ncu` is blocked: `ERR_NVGPUCTRPERM` [`MEASURED`])

1. **Layer 1 — timeline/trace:** `nsys profile` on the process (CUPTI works; `2` events observed) to capture kernels, H2D/D2H, NCCL/P2P, CUDA graph launches; parse CSV with preamble handling [`MEASURED` docs/t4x2-hardware.md §2].
2. **Layer 2 — compiler/SASS:** build with `--ptxas-options=-v` and enforce **0 spill loads/stores** gate per kernel (any spill fails M1 gate); `cuobjdump --list-elf` must show native `sm_75` SASS only (no PTX JIT fallback); disassemble hot kernels for validation [`DERIVED` protocol; `MEASURED` nvcc/CUDA environment].
3. **Layer 3 — analytical roofline counters:** from `step_profile` bytes/flops and measured clocks/bandwidth, compute achieved GB/s vs `554.93 GB/s` dual / `277.4 GB/s` solo, achieved FP16 TFLOPS vs `42.01`/`25.06 TFLOPS`, overlap ratio (`exposed_pcie_h2d / h2d_miss_bytes`), and hit-rate counters; cross-check against `nsys` durations; no hardware PMU dependence [`DERIVED` protocol; `MEASURED` peak values docs/t4x2-hardware.md §1].

---

## 5. Model-Agnostic Core & Plug-in ABI (`t4x2-kaggle-engine/`)

### 5.1 Directory layout

```
t4x2-kaggle-engine/
├── DESIGN.md                    # this locked design
├── CMakeLists.txt               # Ninja, sm_75-only, nvcc 13.0.88, GGML_NATIVE=OFF
├── obs/                         # clean-sheet Pillar 0: probes, JSONL, CUDA_CHECK, waterfall, dump-layer, teardown
├── runtime/                     # clean-sheet model-agnostic: parallel loader, capacity planner, tiered cache,
│                                #   pinned ring + async H2D, boot P2P transport, TP/EP/PP scheduler, graph capture
├── models/                      # plug-ins implementing ArchDescriptor ABI
│   ├── arch_descriptor.hpp      # stable ABI structs (no model-id branches in runtime/)
│   ├── qwen35moe/
│   ├── nemochonk/
│   └── generic_moe/
├── bench/                       # interleaved harness, micro-benchmarks, oracle diff, teardown checks
└── patches/
    └── ggml_t4x2_hooks.patch    # surgical hooks into pinned upstream ggml/llama.cpp 7635c1fd+
```

### 5.2 `ArchDescriptor` ABI (model-agnostic runtime contract)

Each `models/<arch>/` exports a metadata-only descriptor built from GGUF KV/header (never hardcoded model IDs in `runtime/`):

- Identity/parser: `arch_name` (`qwen35moe`, `nemochonk`, `generic_moe`), GGUF version/quant enum validation, required KV keys, tensor-name/tensor-shape map [`MEASURED` patterns from both GGUF audits].
- Block schedule: ordered block kinds (`linear_attn`, `full_attn`, `gdp`, `dsa`, `dense_ffn`, `moe_ffn`), layer indices, mixer/MoE dimensions, expert count/top-k, latent/shared sizes, quantization per tensor.
- Weight/residency classes: `trunk_resident`, `hot_expert_pool`, `cold_expert_streamable`, `host_resident_embedding`, `final_token_head`; byte sizes and alignment; TP shard/EP expert partition rules (`shard_dim`, `allreduce_boundaries_per_layer <= 2` for TP=2 decode) [`DERIVED`].
- Attention/recurrent state descriptors: MQA/GQA head geometry, partial RoPE sections, KV dtype policy (`BF16`/`f16`), GDN conv/state shapes and `ssm_a`/`ssm_dt` semantics, DSA indexer head/top-k/top-k mask rules, GDP/Householder/decay/beta shapes [`MEASURED` `/tmp/m0_arch_audit.md`].
- Execution hooks: layer-major prefill boundary callbacks, `--dump-layer` tensor taps, parity oracle readers; numerical kernels remain in upstream `ggml`/`llama.cpp` behind `ggml_t4x2_hooks.patch` [`DERIVED`].
- `generic_moe` fallback covers standard MoE GGUFs for regression tests; no runtime code may key on `nemochonk`/`qwen35moe` strings outside the plug-in registry [`DERIVED`].

### 5.3 Build contract (`CMakeLists.txt`)

- Ninja generator, **`sm_75`-only** SASS (`-gencode arch=compute_75,code=sm_75`), CUDA Toolkit **`nvcc 13.0.88`** [`MEASURED` docs/t4x2-hardware.md §2].
- **`GGML_NATIVE=OFF`** for Colab/Kaggle binary portability (`AVX`/`AVX2`/`FMA`/`F16C`) [`MEASURED`].
- Resolve CUDA driver against **`/usr/local/nvidia/lib64/libcuda.so.1`** (Kaggle lacks `libcuda.so` stubs; preserve `LD_LIBRARY_PATH` with `/usr/local/nvidia/lib64`) [`MEASURED`].
- Link pinned `ggml`/`llama.cpp` (`7635c1fd`+, NemoChonk PR #35028+ and Qwen35moe present) with `patches/ggml_t4x2_hooks.patch` applied; patch limited to residency/streaming callbacks, graph-capture hooks, TP/EP collective hooks, and tensor taps — no model-math rewrites [`DERIVED`].
- Persist built binaries immediately after linking; never gate persistence on downstream tests [`MEASURED`].

---

## 6. Milestone 1 → Milestone 3 Plan, Rooflines & 4-Level Verification Gates

### 6.1 Derived rooflines (for gates, not marketing)

- **NemoChonk IQ2_S decode:** active read `3.0964 GB/token` [`MEASURED`/`DERIVED` audit §5] → solo `277.4 GB/s`: `11.16 ms/token` = **`89.59 tok/s`**; dual `554.93 GB/s`: `5.58 ms/token` = **`179.22 tok/s`** ceiling [`DERIVED`]. FP16 compute `25.06/41.95 TFLOPS` gives `0.475/0.284 ms/token` (memory-bound) [`DERIVED`]. Stock naive CPU-spillover baseline: `5.29 tok/s` decode / `4.65 tok/s` prefill [`MEASURED` M0-5]; Strata Compact `strata-nemochonk` `66.09 tok/s` bar (with MTP N=2.257, not plain parity) [`MEASURED` manifest].
- **Qwen3.6 decode:** active read `derived ~2.63 GB/token` (trunk `1.379 GB` + 8/256 routed `0.611 GB` + shared `0.134 GB` + router `0.084 GB` + head `0.417 GB`) [`DERIVED` from `/tmp/qwen36_gguf_audit.json` category totals] → dual `554.93 GB/s` ceiling `~211 tok/s`; measured stock decode `62.61–70.76 tok/s` [`MEASURED` M0-4]. Prefill FP16 TC dual peak `78.07 TFLOPS` (`C16F`) / `65.39` (`C32F`) [`MEASURED` docs/t4x2-hardware.md §1].

### 6.2 4-level verification gates (applied per milestone)

1. **L0 — failing-first unit/contract tests:** `obs/` schema validation, fail-loud invalid CLI/env/ring/cap, probe parsing (`memory.max`, `p2p_matrix`, `rlimit`), 100%-sum waterfall invariant, signal/`atexit` teardown guard; tests must fail before implementation and pass after [`DERIVED`].
2. **L1 — kernel/microbenchmark physics:** `2×T4` pure-read `>= 80%` of `554.93 GB/s` (`>= 443.9 GB/s`), forced-spill pinned-ring H2D overlap (async overlap ratio gate, `h2d_miss_bytes` nonzero while exposed time below threshold), direct-P2P 4 KiB AllReduce `~6.27 µs`/layer budget, kernel parity `< 1e-4` max abs vs reference on all 13 GGML quant types/operators [`DERIVED` from measured hardware ceilings].
3. **L2 — oracle parity:** layer/tensor `--dump-layer` comparison (`L2`, `max_abs`, finite checks) + greedy token exact match against captured oracle JSON (`/tmp/qwen36_oracle.json` M0-4, `/tmp/nemochonk_iq2s_oracle.json` M0-5); record `parity_check` events and fail loud on first mismatch [`MEASURED` oracle files].
4. **L3 — system E2E performance/teardown:** `n >= 3` interleaved benchmarks, capacity/cgroup assertions, `0/0 MiB` final GPU VRAM, no orphan processes, `nsys`+`ptxas -v` 0-spill+native `sm_75` SASS checks [`DERIVED`].

### 6.3 Milestone execution plan

- **M1 — `obs/` + physics:** implement Pillar 0 `obs/` and L0 tests; boot probes; JSONL schema; 100%-sum CUDA waterfall; `--dump-layer`; `CUDA_CHECK`/teardown; build pipeline (`Ninja sm_75`, `nvcc 13.0.88`, `GGML_NATIVE=OFF`, `libcuda.so.1` resolution); run `2×T4` micro-benchmarks hitting **`>= 80%` of `554.93 GB/s`**, forced-spill pinned-ring H2D overlap, and **`< 1e-4`** kernel parity; 3-layer `nsys`/ptxas/cuobjdump/roofline gate [`DERIVED`].
- **M2 — Qwen3.6 E2E:** `qwen35moe` plug-in + parallel zero-disk-write loader + capacity planner; run full VRAM (`<= 14,000 MiB`/GPU) and artificial `20 GiB` cap with forced **~40% routed-expert spill**; E2E greedy parity vs `/tmp/qwen36_oracle.json` on all 3 prompts (`--dump-layer` + exact token IDs/top-5 logprobs); cgroup headroom `>= 3.0 GiB`; `0/0 MiB` teardown [`MEASURED` oracle; `DERIVED` gates].
- **M3 — NemoChonk-95B IQ2_S E2E:** `nemochonk` plug-in + GDP/DSA/wide-residual/latent-MoE graph via upstream hooks; enable **`TP=2`/`EP=2`** under P2P regime (fixing stock `-sm tensor` rejection); run full VRAM + `20 GiB` cap; `n >= 3` interleaved benchmarks against stock `llama.cpp` **`5.29 tok/s`** baseline [`MEASURED` M0-5] and Strata **`66.09 tok/s`** bar [`MEASURED` manifest; note MTP caveat], report `pp`/`tg` separately with hit counters and roofline efficiency; verify `0/0 MiB` teardown; parity against `/tmp/nemochonk_iq2s_oracle.json` (first 64 tokens per prompt, with MTP disabled for plain parity) [`MEASURED` oracle; `DERIVED` gates].

### 6.4 Open `GAP`s carried into M1+

- GAP: `hc_*_mix` `[3,3]` semantics vs Strata diagonal retention; exact `IQ2_S` byte offsets/sign order; actual live build/run of upstream NemoChonk on `sm_75` with flash-attention MQA top-k mask + CUDA graphs; `ik_llama.cpp` NemoChonk graph status; model SHA-256 recomputation for both GGUFs (`GAP` noted in M0-4/M0-5 oracle JSONs); split of NemoChonk decoder MTP when benchmarking against Strata `66.09 tok/s` [`GAP`].
