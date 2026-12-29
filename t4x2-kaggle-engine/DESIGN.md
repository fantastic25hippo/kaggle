# `T4x2-kaggle-engine` — Milestone 0 Design Lock (AHP R3 revised)

Sources: `docs/t4x2-hardware.md`, `configs/hardware/t4x2.json`, `configs/models/qwen3.6-35b-a3b-ud-q4km.json`, `KAGGLE_DISCOVERY_LOG.md`, `oracles/*.json`. Rule-4 labels on quantitative claims only. External Strata PoC receipts: OptMem kaggle #94–#97 (`DOCUMENTED` external bar; mirrored in `KAGGLE_DISCOVERY_LOG.md` at PR closeout).

**Pinned upstream core:** `ggml-org/llama.cpp` commit **`7635c1fd4ea1183536bbefe7bf1f2d5aafafdad9`**.

## 1. Base-Engine Decision (Naive Clean-Sheet Falsified)

Build modular `T4x2-kaggle-engine/`:
- **Clean-sheet Pillar 0 `obs/`** and **clean-sheet model-agnostic `runtime/`**: parallel loader, capacity planner, tiered dual-GPU VRAM/RAM expert cache, `1,024–1,536 MiB` pinned staging ring (hard assert `<=3,072 MiB`), async H2D scratch streaming, boot-probed P2P transport, TP/EP/PP scheduler, graph policy.
- **Clean-sheet metadata-driven `models/` plug-ins** (`ArchDescriptor`; `qwen35moe`, `nemochonk`, `generic_moe`).
- **Pinned upstream `ggml`/`llama.cpp` `sm_75` compute/quant/tokenizer core**, connected by a small surgical hook patch (`patches/ggml_t4x2_hooks.patch`).

Naive clean-sheet is falsified: targets span **13 GGML quant types** (`Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `F32`, `BF16`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`) (**MEASURED**); `qwen35moe` needs Gated DeltaNet + partial-mRoPE GQA + MoE; `nemochonk` needs 40-block GDP / 3-way hyper-connections / DSA top-2048 / clamped-`relu^2` latent MoE; **100% greedy parity** (**DOCUMENTED**) rules out bit-exact reimplementation in 5–8k LOC.

Stock `llama.cpp` `7635c1fd` alone fails on Kaggle `2×T4`:
- `-sm tensor` for `nemochonk`: `LLAMA_SPLIT_MODE_TENSOR not implemented for architecture 'nemochonk'` (**MEASURED**, M0-5).
- Default `-sm layer` observed maxima `13,113` vs `9,019 MiB` on GPU0/GPU1: **`4.0 GiB` GPU0/GPU1 load delta** and **`5.75 GiB` free on GPU1** — imbalanced, not a dual-GPU expert pool (**MEASURED** M0-5; **DERIVED** delta).
- Naive 4-vCPU AVX2 offload: NemoChonk IQ2_S **`5.29 tok/s` decode / `4.65 tok/s` prefill** (**MEASURED**, M0-5) versus **`179.22 tok/s` dual-HBM ceiling** at `3.0964 GB/token` active read and `554.93 GB/s` dual GDDR6 (**DERIVED**).

## 2. Fixed 4-Cell Capacity Math, Spillable-Set Invariant, No-mmap Gate

**Binding per-GPU guards:** full `<=13,600 MiB`/GPU = `26.56 GiB` total, `1,760 MiB = 1.72 GiB`/GPU headroom below `15,360 MiB`; cap `<=9,600 MiB`/GPU = `18.75 GiB` total, `5,760 MiB = 5.625 GiB`/GPU headroom. Every cell accounts `~1.50 GiB` total fixed runtime + KV + GDP/GDN state + pre-allocated double-buffered scratch (`~0.75 GiB`/GPU) **inside** its envelope; layout sum <= guard.

**NemoChonk TP=2 Trunk Byte Ledger (`DERIVED` from GGUF audit):**

| TP=2 layout | Tensor groups (GiB) | VRAM |
|---|---|---|
| Mirrored on BOTH GPUs | GDP trunk `0.796` + DSA MQA K/V & indexer `0.054` + router/latent/norms `0.296` = `1.15` × 2 | **`2.30 GiB`** |
| Sharded TP=2 (1× total) | DSA Q/O `0.199` + dense FFN `0.299` + shared experts `0.298` + `lm_head` `0.398` = `1.19` | **`1.19 GiB`** |
| **Total trunk VRAM** | `2.34` unique + `1.15` mirrored duplication = `3.49` + `1.50` runtime/KV/GDP-state/scratch | **`4.99 GiB`** fixed |

**Loader:** no-`mmap` cold pool (`LLAMA_LOAD_MODE_NONE`/`pread` on `N=16–32` separate per-worker fds into `posix_memalign(4096)` anonymous buffers + per-chunk `posix_fadvise(DONTNEED)`); zero `/tmp` weight writes (`/tmp` `0.22 GB/s`, cold parallel read `985–1,032 MiB/s`; **MEASURED**). `DONTNEED` efficacy is **GAP** until L1 `memory.peak <= accounted_ram + 1.5 GiB` + `oom_kill == 0`; if `/sys/fs/cgroup/memory.peak` absent use `VmHWM` + `/proc/meminfo` page-cache delta.

| Cell | Accounted VRAM layout vs binding guard | Peak/budget VRAM/GPU | Host RAM (no-mmap) | Cgroup headroom below `30.0 GiB` (`32,212,254,720 B`) |
|---|---|---|---|---|
| **Qwen3.6 Full** | `20.61 GiB` weights 100% GPU + `~1.50 GiB` fixed runtime/KV/scratch; accounted budget `22.11 GiB` (`11,320 MiB`/GPU; `2,280` below guard / `4,040` physical); M0-4 measured peak `10,815 MiB`/GPU (`2,785` below guard / `4,545` physical) (**MEASURED** M0-4, **DERIVED**) | budget `11,320 <=13,600 MiB`/GPU, measured `10,815 <=13,600` (**DERIVED**) | `~2–3 GiB` (**ESTIMATE**) | **`~27 GiB`** (**DERIVED**) |
| **Qwen3.6 `20,000 MiB` Cap** | 40.3% routed spill = `7.35 GiB` host (**MEASURED** M0-8); `13.26 GiB` weights + `~1.50 GiB` runtime/scratch = `~14.76 GiB` (`~7,557 MiB`/GPU) <=`18.75 GiB` guard (**DERIVED**) | `~7,557 <=9,600 MiB`/GPU; `5,760 MiB`/GPU physical at guard (**DERIVED**) | `7.35` cold + `1.0–1.5` ring + `1.5–2.0` runtime = **`9.85–10.85 GiB`** (**DERIVED/ESTIMATE**) | **`19.15–20.15 GiB`** (**DERIVED**) |
| **NemoChonk IQ2_S Full** | `4.99 GiB` fixed + `21.57 GiB` hot routed (`77.4%` of `27.86 GiB`) = `26.56 GiB` guard; spills **`>=6.29 GiB`** routed (**DERIVED**) | `26.56 GiB` total = `13,600 MiB`/GPU guard; `1,760 MiB = 1.72 GiB`/GPU physical headroom (**DERIVED**) | `6.29` cold + `1.50` `token_embd` + `1.0–1.5` ring + `1.5–2.0` runtime = **`10.29–11.29 GiB`** (**DERIVED/ESTIMATE**) | **`18.71–19.71 GiB`** (**DERIVED**) |
| **NemoChonk IQ2_S `20,000 MiB` Cap** | `4.99 GiB` fixed + `13.76 GiB` hot routed (`49.4%` of `27.86 GiB`) = `18.75 GiB` guard; spills **`>=14.10 GiB`** routed (**DERIVED**) | `18.75 GiB` total = `9,600 MiB`/GPU guard; `5,760 MiB = 5.625 GiB`/GPU physical headroom (**DERIVED**) | `14.10` cold + `1.50` `token_embd` + `1.0–1.5` ring + `1.5–2.0` runtime = **`18.10–19.10 GiB`** (**DERIVED/ESTIMATE**) | **`10.90–11.90 GiB`** (**DERIVED**) |

**VRAM proof:** full `15,360-13,600=1,760 MiB=1.72 GiB`/GPU; cap `15,360-9,600=5,760 MiB=5.625 GiB`/GPU; all layouts <= guard (**DERIVED**). **Spillable-Set Invariant:** `cold_pool ⊆ routed_experts ONLY`; `token_embd` row-lookup only; trunk/shared/latent/router/dense/`lm_head` 100% VRAM-resident; runtime assert in `memory_plan`; violation aborts.

## 3. Parallelism Regimes, Exact TP×EP Schedule, Graph×Spill Split, PHB Model

**Load:** `N=16–32` separate per-worker `open()` fds, range-sharded reads into planned host/GPU buffers, per-chunk `DONTNEED`, zero `/tmp` weight writes.

| Regime | Condition | Parallelism / transport | Placement / compute |
|---|---|---|---|
| **A (v0)** | `batch=1` decode, `p2p_matrix==true` | Graphed Megatron **`TP=2`** (`<=2` direct-P2P AllReduces/layer @`6.27 µs`, `NCCL_P2P_LEVEL=SYS`, `NCCL_SHM_DISABLE=1`; **MEASURED**); **`EP=2`** dual-GPU hot experts | Enables `TP=2`/`EP=2` for `nemochonk`; `554.93 GB/s` dual GDDR6 (**MEASURED/DERIVED**) |
| **B (v0)** | Prefill `M>8` | FP16 Tensor Core `hmma`, FP32 accum; TP=2 if P2P else SHM-safe PP=2; layer-major cold-expert H2D amortization into pre-allocated double-buffered GPU scratch | Final-token-only `lm_head`; **HARD BAN** `GROUPED_DP4A`/`PP_DP4A` prefill + BF16 TC/`is_bf16_supported()` (returns true on `sm_75`; **MEASURED**) |
| **C (v0)** | `p2p_matrix==false` | Boot-probed SHM-safe mode or coarse 2-stage PP (`16–256 MiB` handoffs `1.73–27.18 ms`; **MEASURED**); numeric fallback floor `>=50%` of Regime A `tg` floor | Same tiered cache; no P2P assumption; EP per-GPU pools |
| **D (defer v1)** | Multi-batch `B>=2` | Deferred: coarse PP/SHM-safe only if used; no fine-grain direct-P2P dependency | Deferred with `generic_moe` stub to v1 |

**Exact `nemochonk` TP×EP schedule (PR #35165):** mirror GDP recurrent tensors/states (0 AllReduces in GDP); mirror DSA MQA K/V + indexer; split DSA Q/O + dense FFN + shared experts `TP=2` (`<=2` AllReduces/block; `6 KiB` BF16 / `12 KiB` F32 payload); routed experts `EP=2` whole-expert ownership across GPU0/GPU1, merged in the same FFN AllReduce. Qwen3.6: TP=2 attention/GDN/dense/shared, EP=2 routed.

**Shared half-duplex PHB model:** P2P AllReduce and pinned H2D at `12.34 GB/s` share PCIe Gen3 x16 PHB; model/probe as concurrent streams in L1. **Waterfall flatten rule:** `exposed_pcie_h2d_ms` = unhidden H2D stall only; `hidden_h2d_ms` logged separately; `|sum(buckets) - wall_ms| / wall_ms <= 0.005` (L1-validated; **DERIVED** tolerance).

**Graph × Spill Split Contract (Move 37):**
1. 100%-resident layers/steps run a full-cycle CUDA Graph with **`0` host barriers**.
2. Spilled layers use a fixed-slot device-side slot table (`llama_moe_cache` / `ggml_internal_cache_*`) + bounded async H2D miss pipeline into pre-allocated scratch: zero per-miss graph recapture, zero host spin-poll; explicit miss sync logged in `cpu_launch_sync`.
3. Optional warmup frequency trace pins hottest experts to VRAM.

**Mandatory cache policy:** frequency-weighted + LRU hot-pool admission/eviction (`llama_moe_cache` frequency-seeded + LRU promotion, NEVER static split) with fail-loud hit telemetry (`global_hit_pct_count`, `global_hit_pct_bytes`, `per_gpu_hit_pct`).

**Hard bans (OptMem kaggle #94–#97):** (a) zero host `cudaEventSynchronize` barriers on resident hit path; (b) zero GPU spin-poll host-mapped mailboxes; (c) zero 4-vCPU AVX2 matvec for spilled experts; (d) zero tiny per-block subgraph islands around host barriers; (e) no borrowing/evicting hot VRAM slots for cold staging, use pre-allocated scratch only; (f) no `/tmp` weight writes, no shared-fd `pread`, no ring `>3,072 MiB`, no `is_bf16_supported()` gating.

## 4. Exact Hook Anchors and M1 Step 0 Spike

Surgical anchors in pinned `7635c1fd...`:
- `llama_moe_cache` (`src/llama-moe-cache.cpp`), `llama_moe_cache::{build_lookup,build_experts,copy_experts,upload_experts,flush_uploads,get_experts}`.
- `ggml_internal_cache_assign` / `ggml_internal_cache_book` (`ggml/src/ggml-cuda/internal-ops.cu`); `ggml_cuda_op_mul_mat` / `ggml_cuda_mul_mat_id` (`ggml/src/ggml-cuda/mm.cu`; expert stride `src0->nb[2]`, fallback `i02*nb02`); `ggml_cuda_pool` scratch.
- `ggml_backend_sched_set_copy_callback(sched, llama_context::sched_copy_experts)`.
- `llm_arch_supports_sm_tensor` (`src/llama-arch.cpp`); `llama_meta_device_get_split_state` (`src/llama-model.cpp`).
- `llama_model_loader::load_all_data` (`src/llama-model-loader.cpp`); `llama_context_params::cb_eval` (`ggml_backend_sched_eval_callback` in `ggml/include/ggml-backend.h`).
- Stock `7635c1fd` has no `stream_h2d` symbol; hook adds a dedicated per-device `stream_h2d` to `ggml_backend_cuda_context` for async ring→scratch H2D.

**M1 Step 0 hook spike (`<=1 GPU session`) + kill/fallback:** prove (1) patch applies cleanly to `7635c1fd...`; (2) Ninja `sm_75` compiles; (3) `llama_moe_cache` streams a cold expert to GPU scratch on `stream_h2d`; (4) `nemochonk` loads under `TP=2`; (5) `cb_eval` dumps layer tensor stats. **Kill/fallback trigger:** proofs 1–4 (TP/cache) fail -> balanced `EP=2` layer-split + tiered GPU-scratch cache fallback; proof 5 (`cb_eval` dump) fails -> add/fix layer-tap hook before M2, log in `GRIEVANCES.md`.

## 5. Pillar 0 `obs/` Contract and `ncu`-free 3-Layer Profiling

**Fail-loud CLI/env:** `--obs-dir`, `--obs-jsonl`, `--dump-layer`, `--profile off|step|full`, `--model`, `--cap-vram-mib`, `--ring-mib`, `--p2p auto|on|off`, `--parity-oracle`; env `T4X2_OBS_DIR`, `T4X2_OBS_LEVEL`, `T4X2_RING_MIB`, `T4X2_VRAM_CAP_MIB`, `T4X2_P2P_MODE`, `T4X2_DUMP_LAYER` mapped 1:1 in one parser. Unknown flag/env, `ring_mib >3072`, invalid cap, missing obs dir, probe failure, or non-finite dump aborts non-zero with `error`.

**Boot probes (`boot`):** `p2p_matrix` (`cudaDeviceCanAccessPeer`), ECC, free/total VRAM, driver/CUDA, `sm_75`, `memory.max`/`memory.current`/`memory.peak` (fallback `VmHWM` + `/proc/meminfo` page-cache delta)/`memory.events`, `RLIMIT_MEMLOCK` (`8,388,608 B` **MEASURED**), CUDA pinned cap (`4,096 MiB` **MEASURED**), ring assertion.

**JSONL events:** `boot`; `memory_plan` (VRAM/RAM budgets, resident/spilled bytes, ring/scratch, TP/EP/PP, headroom, spill-set assert); `step_profile` (`pp`/`tg`, waterfall, cache counters, `h2d_miss_bytes`); `parity_check` (oracle, dump summary, logprob deltas, token match); `error` (`CUDA_CHECK` code/name/string/op/context, teardown).

**100%-sum CUDA waterfall:** buckets `trunk`, `resident_experts`, `peer_comm`, `exposed_pcie_h2d`, `cpu_launch_sync`, `other`; residue to `other`; invariant above. Separate `pp`/`tg` `global_hit_pct_count`, `global_hit_pct_bytes`, `per_gpu_hit_pct`, `h2d_miss_bytes`, `hidden_h2d_ms`. `--dump-layer`: `L2`, `max_abs`, `nan_count`, `inf_count`, first 8 `fp32`.

**Forensics/teardown:** `CUDA_CHECK` logs error + last phase; `SIGTERM`/`SIGINT` + `atexit` destroy graphs/caches, sync, query `cudaMemGetInfo`, assert `<= 256 MiB/GPU hard bar (0/0 MiB target)` from `configs/hardware/t4x2.json` + zero engine/dmon PIDs + `oom_kill == 0`.

**3-layer `ncu`-free profiling** (`ncu` blocked: `ERR_NVGPUCTRPERM`; **MEASURED**): (1) `nsys profile` timeline (CUPTI works; graphs, H2D/NCCL); (2) `--ptxas-options=-v` **0-spill gate** + `cuobjdump --list-elf` native `sm_75` SASS; (3) analytical roofline vs measured ceilings (`554.93 GB/s` dual, `277.4 GB/s` solo, `42.01`/`25.06 TFLOPS` FP16; **MEASURED**) and waterfall invariants.

## 6. Model-Agnostic Core, ABI, Build

```
t4x2-kaggle-engine/
  DESIGN.md  CMakeLists.txt
  obs/
  runtime/
  models/{arch_descriptor.hpp,qwen35moe,nemochonk,generic_moe}
  bench/
  patches/ggml_t4x2_hooks.patch
  scripts/doc_lint.sh
  oracles/{qwen36_oracle_summary.json,nemochonk_iq2s_oracle_summary.json}
```

`ArchDescriptor` (GGUF KV/header-driven; no model-ID branches in `runtime/`) declares arch, required KVs, tensor shapes/quants, block schedule, expert topology, residency classes (`trunk_resident`, `hot_expert_pool`, `cold_expert_streamable`, `host_resident_embedding`, `final_token_head`), TP/EP rules, state/KV geometry, prefill callbacks, dump taps; `runtime/` has zero `nemochonk|qwen35moe` references (CI grep).

Build: Ninja, `sm_75`-only (`compute_75,code=sm_75`), `nvcc 13.0.88`, `GGML_NATIVE=OFF`, driver resolution `/usr/local/nvidia/lib64/libcuda.so.1`, preserve `LD_LIBRARY_PATH`; link pinned `7635c1fd`+ with patch; persist binaries immediately after link (**MEASURED** docs/t4x2-hardware.md §2).

## 7. Falsifiable Gates, Parity Contract, Subtraction, Traceability

**L1 physics gates:** `2×T4` pure-read `>=80%` of `554.93 GB/s` (`>=443.9 GB/s`); one full `TP=2` decode layer `>=70%` dual roof; concurrent `6 KiB`/`12 KiB` AllReduce + pinned H2D on PHB (P2P `<=12 µs` or SHM fallback `<=45 µs`); pageable→ring→scratch cold stream `>=10.0 GB/s`; `exposed_pcie_h2d <=20%` of `miss_bytes/12.34 GB/s`; `ggml` quant ops `0` ULP diff, synthetic FP16 WMMA `<=1e-4 max_abs` vs FP32; `ptxas -v` `0` spills + native `sm_75` SASS; no-mmap `DONTNEED` `memory.peak <= accounted_ram + 1.5 GiB` + `oom_kill==0`.

**L2 parity gates (per-cell oracle binding):** full-VRAM GPU-to-GPU cells vs `baseline_full_vram`: `64/64` exact greedy IDs + chosen-token logprob `max_abs <=0.02`. Spilled/`20 GiB`-cap cells vs `baseline_full_vram` (Qwen3.6) / `baseline_cpu_spillover` (NemoChonk): `64/64` exact greedy IDs + chosen-token logprob `max_abs <=0.10` (M0-8 spread `0.0626–0.0701`). `--dump-layer` vs stock `7635c1fd` `cb_eval`: `nan_count==0 && inf_count==0`, `relative_L2 <=1e-2`, `max_abs <=5e-2` (`<=1e-3` max_abs resident GPU-to-GPU), fail loud on breach. Add 2nd-pass determinism on Qwen `20 GiB` cap & NemoChonk.

**Model Integrity Preflight Gate (`model_integrity_hash_gate`):** verify `file_size + GGUF magic + header tensor_count + SHA-256` before M2/M3; Qwen3.6 pinned `ac0e2c1189e055faa36eff361580e79c5bd6f8e76bffb4ce547f167d53e31a61` (`configs/models/qwen3.6-35b-a3b-ud-q4km.json`; size+magic verified M0-11); NemoChonk pinned `b069ce9b8cccaf8d7fd03c632e9558d175b5d6b530da5990813cab950755816d` (M0-11 measured on live VM), both in `oracles/*.json`.

**L3 numeric throughput gates** (`n>=3` interleaved, plain MTP-off parity; if hardware wall hit, report honest roofline ceiling):
- Qwen3.6 Full: **`tg >=78 tok/s`** suite, **`>=70.76 tok/s`** short p3 (`>= stock interleaved`); **`pp >=120 tok/s`** short p3 / **`>=1,000 tok/s`** long `M=1024`. Qwen3.6 `20 GiB` Cap (`50.5 tok/s` H2D roof): **`tg >=32 tok/s`** (`>=1.6×` stock `19.4–20.3 tok/s`).
- NemoChonk Full: **`tg >=52.9 tok/s`** (`10×` stock `5.29 tok/s` floor; stretch **`>=66.09 tok/s`** plain parity vs `DOCUMENTED` external `66.09 tok/s` MTP bar / `~29.3 tok/s` MTP-normalized; OptMem kaggle #94–#97, mirrored in `KAGGLE_DISCOVERY_LOG.md`), **`pp >=100 tok/s`** (`M=256/1024`; `>=21×` stock `4.65 tok/s`).
- NemoChonk `20 GiB` Cap: `49.4%` static hot -> uniform spill `0.506 × 0.584 = 0.296 GB/tok` -> `24.0 ms` H2D -> `41.7 tok/s` uniform overlapped roof; hard gate **`tg >=40 tok/s` AND `global_hit_pct_bytes >=65%`** (`<=0.204 GB/tok` cold H2D; stretch **`>=52.9 tok/s`** at `>=72%` hit rate), **`pp >=60 tok/s`** (`M=256/1024` prompts).
- Regime C (`p2p=false`) numeric fallback floor: **`>=50%`** of Regime A `tg` floor, logged explicitly when VM boots `p2p=false`.

**Single teardown gate:** `<= 256 MiB/GPU hard bar (0/0 MiB target)` from `configs/hardware/t4x2.json` + zero engine/dmon PIDs in `ps` + `oom_kill==0`.

**Radical subtraction (v0 critical path):** keep Regimes A, B, C; defer Regime D multi-batch and `generic_moe` stub to v1; one canonical CLI flag surface (env overrides map 1:1 inside unified parser).

**Doc Lint & Post-M1 Prune Rule:** `t4x2-kaggle-engine/scripts/doc_lint.sh` asserts Rule-4 labels on numeric tables, zero ephemeral scratch path citations in `DESIGN.md`, and pre-registers pruning duplicated CLI/JSONL prose from `DESIGN.md` once `obs/` code + `obs_tests` enforce them in M1.

**Invariant → executable check traceability:**

| Invariant / ban | Named check |
|---|---|
| No model-ID branches in `runtime/` | CI grep `nemochonk\|qwen35moe` ==0 + `runtime_arch_agnostic_test` |
| Fail-loud CLI/env, JSONL, waterfall | `obs_tests` (`|sum-wall|/wall<=0.005`) |
| Ring `1,024–1,536 MiB`, hard `<=3,072 MiB` | `obs_tests::ring_bounds` + `memory_plan` assert |
| `cold_pool ⊆ routed_experts ONLY` | `memory_plan` assert `spill_set_violation` |
| No-mmap `DONTNEED` + cgroup | `l1_cgroup_no_mmap_gate` (`memory.peak<=accounted+1.5 GiB`, `oom_kill==0`) |
| Zero host sync on resident hit path | `sync_counter==0` + `step_profile.cpu_launch_sync` |
| No GPU spin-poll mailbox | CI grep banned spin symbols + `sync_counter==0` |
| No AVX2 matvec for spilled experts | `spilled_expert_cpu_fallback_count==0` assert + CI grep |
| No tiny per-block subgraph islands | `graph_capture_stats` / `nsys` host-sync check |
| No per-miss graph recapture | `graph_recapture_count == 0` in `step_profile` |
| TP AllReduce budget | `tp_ep_allreduce_budget_check` (`<=2` AR/block, `0` GDP AR) |
| No hot-slot eviction for cold staging | `hot_eviction_on_miss_count==0` in `step_profile` |
| No prefill DP4A/BF16 TC/`is_bf16_supported()` | CI grep + `l1_prefill_flag_check` |
| Zero `/tmp` weight writes; no shared-fd `pread` | `loader_tests` syscall audit + CI grep |
| 0 spills + native `sm_75` SASS | `l1_build_gate` (`ptxas -v`, `cuobjdump --list-elf`) |
| 100% greedy parity + logprobs + taps | `l2_parity_gate` vs `oracles/*.json` + `cb_eval` |
| Model hashes verified before M2/M3 | `model_integrity_hash_gate` |
| Doc lint + post-M1 prune | `scripts/doc_lint.sh` + `doc_lint_ci` |
| Teardown `<= 256 MiB/GPU hard bar (0/0 MiB target)`, no PIDs/OOM | `teardown_gate` |

## 8. M1 → M3 Execution Plan

- **M1:** implement `obs/`, loader, ring/scratch, hook step-0 spike; run L0 obs tests, L1 physics gates, stock `7635c1fd` `cb_eval` taps.
- **M2:** `qwen35moe` plug-in; full-VRAM + `20 GiB` cap (40% spill) E2E parity vs `oracles/qwen36_oracle_summary.json` + layer taps; cgroup/teardown gates.
- **M3:** `nemochonk` plug-in (TP=2/EP=2 or fallback); full-VRAM + `20 GiB` cap; `n>=3` interleaved vs stock `5.29 tok/s` and documented external `66.09 tok/s` bar (§7); parity vs `oracles/nemochonk_iq2s_oracle_summary.json` + determinism 2nd pass; `0/0 MiB` teardown.
