# `T4x2-kaggle-engine` — Milestone 0 Design Lock (AHP R1 revised)

Sources: [`docs/t4x2-hardware.md`](../docs/t4x2-hardware.md), [`configs/hardware/t4x2.json`](../configs/hardware/t4x2.json), [`configs/models/qwen3.6-35b-a3b-ud-q4km.json`](../configs/models/qwen3.6-35b-a3b-ud-q4km.json), [`KAGGLE_DISCOVERY_LOG.md`](../KAGGLE_DISCOVERY_LOG.md), [`oracles/qwen36_oracle_summary.json`](oracles/qwen36_oracle_summary.json), [`oracles/nemochonk_iq2s_oracle_summary.json`](oracles/nemochonk_iq2s_oracle_summary.json). Hardware tables are not restated; use the linked references. Rule-4 labels appear on quantitative claims only.

**Pinned upstream core:** `ggml-org/llama.cpp` commit **`7635c1fd4ea1183536bbefe7bf1f2d5aafafdad9`**.

## 1. Base-Engine Decision (Naive Clean-Sheet Falsified)

Build modular `T4x2-kaggle-engine/`:
- **Clean-sheet Pillar 0 `obs/`** and **clean-sheet model-agnostic `runtime/`**: parallel loader, capacity planner, tiered dual-GPU VRAM/RAM expert cache, `1,024–1,536 MiB` pinned staging ring (hard assert `<=3,072 MiB`), async H2D scratch streaming, boot-probed P2P transport, TP/EP/PP scheduler, graph policy.
- **Clean-sheet metadata-driven `models/` plug-ins** (`ArchDescriptor`; `qwen35moe`, `nemochonk`, `generic_moe`).
- **Pinned upstream `ggml`/`llama.cpp` `sm_75` compute/quant/tokenizer core**, connected by a small surgical hook patch (`patches/ggml_t4x2_hooks.patch`).

Naive clean-sheet C++/CUDA is falsified: targets span **13 GGML quant types** (`Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `F32`, `BF16`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`) (**MEASURED**, GGUF headers); `qwen35moe` needs Gated DeltaNet + partial-mRoPE GQA + MoE; `nemochonk` needs 40-block GDP / 3-way hyper-connections / DSA top-2048 / clamped-`relu^2` latent MoE; and the bar is **100% greedy parity** (**DOCUMENTED** milestones). Reimplementing these bit-exact paths is not a 5–8k LOC deliverable.

Stock `llama.cpp` `7635c1fd` alone fails on Kaggle `2×T4`:
- `-sm tensor` for `nemochonk`: `LLAMA_SPLIT_MODE_TENSOR not implemented for architecture 'nemochonk'` (**MEASURED**, M0-5).
- Default `-sm layer` observed maxima `13,113` vs `9,019 MiB` on GPU0/GPU1: **`4.0 GiB` GPU0/GPU1 load delta** and **`5.75 GiB` free on GPU1** — imbalanced, not a dual-GPU expert pool (**MEASURED** M0-5; **DERIVED** delta).
- Naive 4-vCPU AVX2 offload: NemoChonk IQ2_S **`5.29 tok/s` decode / `4.65 tok/s` prefill** (**MEASURED**, M0-5) versus **`179.22 tok/s` dual-HBM ceiling** at `3.0964 GB/token` active read and `554.93 GB/s` dual GDDR6 (**DERIVED**).

## 2. Fixed 4-Cell Capacity Math, Spillable-Set Invariant, No-mmap Gate

Envelope definitions: full `<=14,000 MiB = 13.67 GiB`/GPU (guard `<=13,600 MiB`/GPU; total `27.34 GiB`); `20,000 MiB` cap `<=10,000 MiB = 9.77 GiB`/GPU (guard `<=9,600 MiB`/GPU; total `19.53 GiB`). Every cell accounts for **`~1.50 GiB` total fixed runtime + KV + GDP/GDN state + pre-allocated double-buffered GPU scratch (`~0.75 GiB`/GPU)** **inside** its VRAM envelope. Loader uses **no-`mmap` cold pool**: `LLAMA_LOAD_MODE_NONE` / `pread` on **`N=16–32` separate per-worker fds** into `posix_memalign(4096)` anonymous buffers plus per-chunk `posix_fadvise(DONTNEED)`; zero `/tmp` weight writes (`/tmp` writes `0.22 GB/s`, parallel cold read `985–1,032 MiB/s`; **MEASURED**, docs/t4x2-hardware.md §4). `DONTNEED` efficacy is **GAP** until L1 proves `memory.peak <= accounted_ram + 1.5 GiB` and `memory.events oom_kill == 0`.

| Cell | Accounted VRAM layout | Peak VRAM/GPU & guard | Host RAM (no-mmap) | Cgroup headroom below `30.0 GiB` (`32,212,254,720 B`) |
|---|---|---|---|---|
| **Qwen3.6 Full** | `20.61 GiB` weights 100% GPU + `~1.0 GiB` runtime/KV + fixed buffers; measured total peak `10,815 MiB`/GPU (**MEASURED** M0-4) | `10,815 MiB`/GPU; `4,545 MiB`/GPU physical headroom (**DERIVED**) | `~2–3 GiB` (**ESTIMATE**) | **`~27 GiB`** (**DERIVED**) |
| **Qwen3.6 `20,000 MiB` Cap** | 40.3% routed-expert spill = `7.35 GiB` host (**MEASURED** M0-8); `13.26 GiB` weights + `~1.50 GiB` runtime/scratch = `~14.76 GiB` (`~7,557 MiB`/GPU, guard `<=9,600 MiB`) (**DERIVED**) | `~7,557 MiB`/GPU (**DERIVED**) | `7.35` cold + `1.0–1.5` ring + `1.5–2.0` runtime = **`9.85–10.85 GiB`** (**DERIVED/ESTIMATE**) | **`19.15–20.15 GiB`** (**DERIVED**) |
| **NemoChonk IQ2_S Full** | `2.34 GiB` trunk + `1.50 GiB` runtime/KV/GDP-state/scratch = `3.84 GiB` fixed -> `23.50 GiB` hot routed experts (`84.4%` of `27.86 GiB`) -> spills **`>=4.36 GiB`** routed experts (**DERIVED**) | Guard `<=13,600 MiB`/GPU; envelope `27.34 GiB` total (**DERIVED**) | `4.36` cold + `1.50` `token_embd` + `1.0–1.5` ring + `1.5–2.0` runtime = **`8.36–9.36 GiB`** (**DERIVED/ESTIMATE**) | **`20.64–21.64 GiB`** (**DERIVED**) |
| **NemoChonk IQ2_S `20,000 MiB` Cap** | `3.84 GiB` fixed -> `15.69 GiB` hot routed (`56.3%` of `27.86 GiB`) -> spills **`>=12.17 GiB`** routed experts (**DERIVED**) | Guard `<=9,600 MiB`/GPU; envelope `19.53 GiB` total (**DERIVED**) | `12.17` cold + `1.50` `token_embd` + `1.0–1.5` ring + `1.5–2.0` runtime = **`16.17–17.17 GiB`** (**DERIVED/ESTIMATE**) | **`12.83–13.83 GiB`** (**DERIVED**) |

**VRAM headroom proof:** full cells `15,360 - 14,000 = 1,360 MiB`/GPU (`1.328 GiB`) minimum; capped cells `15,360 - 10,000 = 5,360 MiB`/GPU (`5.234 GiB`) minimum (**DERIVED**). **Spillable-Set Invariant:** `cold_pool ⊆ routed_experts ONLY`; `token_embd` is row-lookup only; all trunk/shared/latent/router/dense/`lm_head` tensors are 100% VRAM-resident. Enforced by runtime assertion in `memory_plan`; any violation aborts.

## 3. Parallelism Regimes, Exact TP×EP Schedule, Graph×Spill Split, PHB Model

**Load:** `N=16–32` separate per-worker `open()` fds, range-sharded reads into planned host/GPU buffers, per-chunk `DONTNEED`, zero `/tmp` weight writes.

| Regime | Condition | Parallelism / transport | Placement / compute |
|---|---|---|---|
| **A (v0)** | `batch=1` decode, `p2p_matrix==true` | Graphed Megatron **`TP=2`**: `<=2` direct-P2P AllReduces/layer at `6.27 µs`, `NCCL_P2P_LEVEL=SYS`, `NCCL_SHM_DISABLE=1` (**MEASURED** direct-P2P 4 KiB); **`EP=2`** dual-GPU hot experts | Enables `TP=2`/`EP=2` for `nemochonk`; hot pool spans GPU0/GPU1 unlocking `554.93 GB/s` dual GDDR6 (**MEASURED/DERIVED**) |
| **B (v0)** | Prefill `M>8` | FP16 Tensor Core `hmma`, FP32 accum; TP=2 if P2P else SHM-safe PP=2; layer-major cold-expert H2D amortization into pre-allocated double-buffered GPU scratch | Final-token-only `lm_head`; **HARD BAN** `GROUPED_DP4A`/`PP_DP4A` prefill and BF16 TC/`is_bf16_supported()` (returns true on `sm_75` despite no BF16 TC; **MEASURED**, docs/t4x2-hardware.md §1) |
| **C (v0)** | `p2p_matrix==false` | Boot-probed SHM-safe mode or coarse 2-stage PP (`16–256 MiB` handoffs `1.73–27.18 ms`; **MEASURED**) | Same tiered cache; no P2P assumption; EP per-GPU pools |
| **D (defer v1)** | Multi-batch `B>=2` | Deferred: coarse PP/SHM-safe only if used; no fine-grain direct-P2P dependency | Deferred with `generic_moe` stub to v1 |

**Exact `nemochonk` TP×EP schedule (following PR #35165):** mirror GDP recurrent tensors & states (**0 AllReduces inside GDP**); mirror DSA MQA K/V & indexer; split DSA Q/O + dense FFN + shared experts **`TP=2`** (`<=2` AllReduces/block; `6 KiB` BF16 / `12 KiB` F32 payload); partition routed experts **`EP=2`** (whole-expert ownership across GPU0/GPU1, merged in the same FFN AllReduce). Qwen3.6 uses TP=2 on attention/GDN/dense/shared, EP=2 on routed experts.

**Shared half-duplex PHB model:** P2P AllReduce and pinned H2D at `12.34 GB/s` share PCIe Gen3 x16 PHB; model them as concurrent streams and probe contention in L1. **Waterfall flatten rule:** `exposed_pcie_h2d_ms` counts only unhidden H2D stall; `hidden_h2d_ms` is logged separately; `|sum(buckets) - wall_ms| / wall_ms <= 0.005` (*requires* L1 concurrency validation; **DERIVED** tolerance).

**Graph × Spill Split Contract (Move 37):**
1. 100%-resident layers/steps run a full-cycle CUDA Graph with **`0` host barriers**.
2. Spilled layers use a fixed-slot device-side slot table (`llama_moe_cache` / `ggml_internal_cache_*`) + bounded async H2D miss pipeline into pre-allocated scratch: zero per-miss graph recapture, zero host spin-poll; explicit miss sync logged in `cpu_launch_sync`.
3. Optional warmup frequency trace pins hottest experts to VRAM.

**Hard bans:** (a) zero host `cudaEventSynchronize` barriers on 100%-resident hit path; (b) zero GPU spin-polling host-mapped mailboxes (Strata L6); (c) zero 4-vCPU AVX2 matvec fallback for spilled experts; (d) zero tiny per-block subgraph islands around host barriers (Strata W2_2); (e) no borrowing/evicting hot VRAM slots for cold staging (Strata L7) — staging uses pre-allocated scratch only; (f) no `/tmp` weight writes, no shared-fd `pread`, no ring `>3,072 MiB`, no `is_bf16_supported()` dtype gating.

## 4. Exact Hook Anchors and M1 Step 0 Spike

Surgical anchors in pinned `7635c1fd...`:
- `llama_moe_cache` (`src/llama-moe-cache.cpp`), `llama_moe_cache::{build_lookup,build_experts,copy_experts,upload_experts,flush_uploads,get_experts}`.
- `ggml_internal_cache_assign` / `ggml_internal_cache_book` (`ggml/src/ggml-cuda/internal-ops.cu`); `ggml_cuda_op_mul_mat` / `ggml_cuda_mul_mat_id` (`ggml/src/ggml-cuda/mm.cu`; expert stride `src0->nb[2]`, fallback `i02*nb02`); `ggml_cuda_pool` scratch.
- `ggml_backend_sched_set_copy_callback(sched, llama_context::sched_copy_experts)`.
- `llm_arch_supports_sm_tensor` (`src/llama-arch.cpp`); `llama_meta_device_get_split_state` (`src/llama-model.cpp`).
- `llama_model_loader::load_all_data` (`src/llama-model-loader.cpp`); `llama_context_params::cb_eval` (`ggml_backend_sched_eval_callback` in `ggml/include/ggml-backend.h`).
- Stock `7635c1fd` has no `stream_h2d` symbol; hook adds a dedicated per-device `stream_h2d` to `ggml_backend_cuda_context` for async ring→scratch H2D.

**M1 Step 0 timeboxed hook spike + kill/fallback:** prove (1) patch applies cleanly to `7635c1fd...`; (2) Ninja `sm_75` build compiles; (3) `llama_moe_cache` streams a cold expert into GPU scratch on `stream_h2d`; (4) `nemochonk` loads under `TP=2`; (5) `cb_eval` dumps layer tensor stats. **Kill/fallback:** if `nemochonk` `TP=2` fails parity, fall back to balanced `EP=2` layer-split + tiered GPU-scratch cache and log in `GRIEVANCES.md`.

## 5. Pillar 0 `obs/` Contract and `ncu`-free 3-Layer Profiling

**Fail-loud CLI/env:** `--obs-dir`, `--obs-jsonl`, `--dump-layer`, `--profile off|step|full`, `--model`, `--cap-vram-mib`, `--ring-mib`, `--p2p auto|on|off`, `--parity-oracle`, `--dump-layer`; env `T4X2_OBS_DIR`, `T4X2_OBS_LEVEL`, `T4X2_RING_MIB`, `T4X2_VRAM_CAP_MIB`, `T4X2_P2P_MODE`, `T4X2_DUMP_LAYER` mapped 1:1 in one parser. Unknown flag/env, `ring_mib >3072`, invalid cap, missing obs dir, probe failure, or non-finite dump aborts non-zero and writes `error`.

**Boot probes (`boot`):** `p2p_matrix` via `cudaDeviceCanAccessPeer`, ECC, free/total VRAM, driver/CUDA versions, `sm_75`, `memory.max`/`memory.current`/`memory.peak`/`memory.events`, `RLIMIT_MEMLOCK` (`8,388,608 B` **MEASURED**), CUDA pinned cap (`4,096 MiB` **MEASURED**), ring allocation assertion.

**JSONL events:** `boot`; `memory_plan` (VRAM/RAM budgets, resident/spilled bytes, ring/scratch, TP/EP/PP, headroom, spill-set assert); `step_profile` (phase `pp`/`tg`, waterfall, cache counters, `h2d_miss_bytes`); `parity_check` (oracle, layer dump summary, logprob deltas, token match); `error` (`CUDA_CHECK` code/name/string/op/context, teardown state).

**100%-sum CUDA waterfall:** non-overlapping buckets `trunk`, `resident_experts`, `peer_comm`, `exposed_pcie_h2d`, `cpu_launch_sync`, `other`; residue to `other`; invariant above. Separate `pp`/`tg` `global_hit_pct_count`, `global_hit_pct_bytes`, `per_gpu_hit_pct`, `h2d_miss_bytes`, `hidden_h2d_ms`. `--dump-layer`: `L2`, `max_abs`, `nan_count`, `inf_count`, first 8 `fp32` values.

**Forensics/teardown:** `CUDA_CHECK` logs error + last phase; `SIGTERM`/`SIGINT` + `atexit` destroy graphs/caches, sync, query `cudaMemGetInfo`, assert `<=256 MiB`/GPU hard bar from `configs/hardware/t4x2.json`; target **`0/0 MiB`** + zero engine/dmon PIDs + `oom_kill == 0`.

**3-layer `ncu`-free profiling** (`ncu` blocked: `ERR_NVGPUCTRPERM`; **MEASURED**): (1) `nsys profile` timeline (CUPTI works; CUDA graph launches, H2D/NCCL); (2) `--ptxas-options=-v` **0-spill gate** + `cuobjdump --list-elf` native `sm_75` SASS; (3) analytical roofline counters vs measured ceilings (`554.93 GB/s` dual, `277.4 GB/s` solo, `42.01`/`25.06 TFLOPS` FP16; **MEASURED** docs/t4x2-hardware.md §1) and waterfall invariants.

## 6. Model-Agnostic Core, ABI, Build

```
t4x2-kaggle-engine/
  DESIGN.md  CMakeLists.txt
  obs/        # Pillar 0
  runtime/    # parallel loader, capacity planner, tiered cache, ring/H2D, transport, TP/EP/PP, graph policy
  models/     # arch_descriptor.hpp, qwen35moe/, nemochonk/, generic_moe/
  bench/      # interleaved harness, microbenchmarks, oracle diff, teardown
  patches/ggml_t4x2_hooks.patch
  oracles/{qwen36_oracle_summary.json,nemochonk_iq2s_oracle_summary.json}
```

`ArchDescriptor` (built from GGUF KV/header; no model-ID branches in `runtime/`) declares: arch name, required KVs, tensor shapes/quant types, block schedule/kinds, expert topology, residency classes (`trunk_resident`, `hot_expert_pool`, `cold_expert_streamable`, `host_resident_embedding`, `final_token_head`), TP shard/EP partition rules, state/KV geometry, layer-major prefill callbacks, dump taps. `runtime/` must contain zero `nemochonk|qwen35moe` references (CI grep).

Build: Ninja, `sm_75`-only (`compute_75,code=sm_75`), `nvcc 13.0.88`, `GGML_NATIVE=OFF`, driver resolution `/usr/local/nvidia/lib64/libcuda.so.1`, preserve `LD_LIBRARY_PATH`; link pinned `7635c1fd`+ with patch; persist binaries immediately after link (**MEASURED** docs/t4x2-hardware.md §2).

## 7. Falsifiable Gates, Parity Contract, Subtraction, Traceability

**L1 physics gates:** `2×T4` pure-read `>=80%` of `554.93 GB/s` (`>=443.9 GB/s`); one full `TP=2` decode layer `>=70%` dual roof; concurrent `6 KiB`/`12 KiB` AllReduce + pinned H2D on PHB measured (probe-conditional P2P `<=12 µs` or SHM fallback `<=45 µs`); end-to-end pageable→pinned ring→GPU scratch cold stream `>=10.0 GB/s`; `exposed_pcie_h2d <=20%` of `miss_bytes / 12.34 GB/s`; `ggml` quant ops bit-identical (`0` ULP) and standalone synthetic FP16 WMMA microbench `<=1e-4 max_abs` vs FP32; `--ptxas-options=-v` `0` spills + native `sm_75` SASS; no-mmap `DONTNEED` `memory.peak <= accounted_ram + 1.5 GiB` + `oom_kill==0`.

**L2 parity gates:** `100%` exact greedy generated token-ID match (64/64 × 3 prompts) vs durable `oracles/*.json` + chosen-token logprob `max_abs <=0.05` + `--dump-layer` (`L2`, `max_abs`, `nan==0`, `inf==0`) vs reference `cb_eval` taps captured on stock `7635c1fd` during M1/M2; include NemoChonk determinism 2nd-pass check.

**L3 numeric throughput gates** (`n>=3` interleaved, plain MTP-off parity; if hardware wall hit, report honest roofline ceiling):
- Qwen3.6 Full: `tg >=78 tok/s` (suite) / `>=68 tok/s` (short p3). Qwen3.6 `20 GiB` Cap (40% spill, `50.5 tok/s` H2D roof): **`tg >=32 tok/s`** (`>=1.6×` stock `19.4–20.3 tok/s`).
- NemoChonk Full: **`tg >=52.9 tok/s`** (`10×` stock `5.29 tok/s` floor; stretch `>=66.09 tok/s` plain parity vs Strata `66.09` MTP / `~29.3` MTP-normalized), **`pp >=100 tok/s`** (`>=21×` stock `4.65 tok/s`).
- NemoChonk `20 GiB` Cap (`48 tok/s` uniform H2D roof): **`tg >=25 tok/s`** (`>=4.7×` stock floor; stretch `>=40 tok/s` with hot-skew hit rate), **`pp >=60 tok/s`**.
- P2P-absent Regime C fallback floor logged explicitly when VM boots `p2p=false`.

**Single teardown gate:** `<=256 MiB`/GPU hard bar (`configs/hardware/t4x2.json`), target `0/0 MiB` + zero engine/dmon PIDs in `ps` + `oom_kill==0`.

**Radical subtraction (v0 critical path):** keep Regimes A, B, C; defer Regime D multi-batch and `generic_moe` stub to v1; one canonical CLI flag surface (env overrides map 1:1 inside unified parser).

**Invariant → executable check traceability:**

| Invariant / ban | Named check |
|---|---|
| No model-ID branches in `runtime/` | CI grep `nemochonk\|qwen35moe` in `runtime/` == 0; `runtime_arch_agnostic_test` |
| Fail-loud CLI/env, JSONL schemas, waterfall sum | `obs_tests` (invalid args abort; schema validators; `|sum-wall|/wall<=0.005`) |
| Ring default `1,024–1,536 MiB`, hard `<=3,072 MiB` | `obs_tests::ring_bounds` + `memory_plan` assert |
| `cold_pool ⊆ routed_experts ONLY` | `memory_plan` assert `spill_set_violation` |
| No-mmap `DONTNEED`, cgroup OOM safety | `l1_cgroup_no_mmap_gate`: `memory.peak<=accounted+1.5 GiB`, `oom_kill==0` |
| Zero host sync on resident hit path | `sync_counter==0` assert + `step_profile.cpu_launch_sync` |
| No GPU spin-poll host mailbox | CI grep banned spin symbols + `sync_counter==0` |
| No AVX2 matvec for spilled experts | `spilled_expert_cpu_fallback_count==0` assert + CI grep |
| No tiny per-block subgraph islands | `graph_capture_stats` / `nsys` host-sync check |
| No hot-slot eviction for cold staging | `hot_eviction_on_miss_count==0` in `step_profile` |
| No prefill DP4A/BF16 TC/`is_bf16_supported()` | CI grep + `l1_prefill_flag_check` runtime guard |
| Zero `/tmp` weight writes; no shared-fd `pread` | `loader_tests` fd/write syscall audit + CI grep |
| 0 spills + native `sm_75` SASS | `l1_build_gate` (`ptxas -v`, `cuobjdump --list-elf`) |
| 100% greedy parity + logprobs + layer taps | `l2_parity_gate` vs `oracles/*.json` + `cb_eval` references |
| Teardown `0/0 MiB`, no PIDs, no OOM | `teardown_gate` |

## 8. M1 → M3 Execution Plan

- **M1:** implement `obs/`, loader, ring/scratch, hook step-0 spike; run L0 obs tests, L1 microbenchmarks/gates, stock `7635c1fd` `cb_eval` reference taps, and physics checks.
- **M2:** `qwen35moe` plug-in; full-VRAM + `20 GiB` cap (40% forced routed spill) E2E parity vs `oracles/qwen36_oracle_summary.json` and layer taps; cgroup/teardown gates.
- **M3:** `nemochonk` plug-in (TP=2/EP=2 or spike fallback); full-VRAM + `20 GiB` cap; `n>=3` interleaved benchmarks vs stock `5.29 tok/s` and Strata `66.09 tok/s` bars; parity vs `oracles/nemochonk_iq2s_oracle_summary.json` + determinism 2nd pass; `0/0 MiB` teardown.
