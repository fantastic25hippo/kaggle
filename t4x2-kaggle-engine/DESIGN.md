# `T4x2-kaggle-engine` v1 Design Lock

Single source of truth: `configs/hardware/t4x2.json` (CMake-generated `t4x2_hardware_config.hpp`, Go `SafetyCeilingMiB()`, and `kgrun qualify` (`internal/qualify/`)). Quantitative claims carry Rule-4 labels (**MEASURED**, **DOCUMENTED**, **DERIVED**, **ESTIMATE**, **GAP**). Target workload example: NemoChonk-Nano-95B-A7B-IQ2_S (`DOCUMENTED`, `KAGGLE_DISCOVERY_LOG.md`); engine core is model-agnostic with zero model IDs in C++/Go/rules/configs.

## 1. Architecture: `Option (B-inside-llamacpp)` (`t4x2_tp_moe_cache`)

Pinned upstream `ggml-org/llama.cpp @ 7635c1fd4ea1183536bbefe7bf1f2d5aafafdad9` (`DOCUMENTED`). `Option (a)` standalone `<=300 LOC` wrapper is falsified by 7 coupled `META`/single-device barriers (`>600-1000 LOC`; **DERIVED**). Instead implement `t4x2_tp_moe_cache` inside the pinned core (`--t4x2-tp-cache=0|1`), reusing GGUF/GDP/DSA/13 `sm_75` quant kernels, `META` `TP=2` trunk and HTTP server.

- **`SPLIT_AXIS_1` `output.weight` (`DOCUMENTED`)** with automatic `1 MiB/tok` meta gather for exact CPU `log_softmax`; patch must never force `MIRRORED`.
- **CPU `token_embd.weight` (`1.50 GiB` BF16, `DOCUMENTED`)**: Split 0 CPU `get_rows` (`6-12 KiB/tok` H2D); Split 1 runs all 40 GPU layers in `META` (`0` VRAM cost, `0` host syncs inside `META` Split 1; **DERIVED**).
- **`META` per-subgraph CUDA Graphs** separated by `comm_allreduce` (`DOCUMENTED`); lockstep `TP=2` FFN-dim banks with fused local `routed+shared` pre-AR sum (`40-48` ARs/tok; **DERIVED**). `IQ2_S` `mul_mat_id` on `sm_75` is graph-capturable at `B=1` (**DOCUMENTED**).
- **Fused doorbell bounce ring (shipped):** fused `cache_assign` + `cuStreamWaitValue32` doorbell pump (`1.924 us/layer`, `1.950%`, `cudaLaunchHostFunc=0`; **MEASURED**, `bench/run1a_phase05b_spike_receipt.json`); `T4X2_HOST_CALL_MODE` direct-exec `cudaLaunchHostFunc` retained only as diagnostic fallback (falsified on `2x T4` by the `85.64-86.04 us/layer` floor, **MEASURED**): `256 MiB` mapped pinned ring = `2 x 128 MiB` (`ring_min_mib=128`); `ctx.device` indexing gives disjoint GPU0/GPU1 halves (`ring_base + dev*128 MiB`). Four code-grounded fixes: **Trap A1** (`cache_fill` returns `MIRRORED` for `fills MIRRORED` + `bank SPLIT_AXIS_1/0`; `cache_assign`/`cache_book`/`host_call` stay lockstep); **Trap A2** (per-device `op_params`, index half, args slot, `req_per_dev[dev]`); **Trap B** (direct-exec flag invokes `req->fn(req->user)` on CUDA callback thread with zero CUDA API calls, `<1 us` on `n_miss==0`); **Trap C** (`event_post_host` recorded after `cudaLaunchHostFunc`; `fill_stream` waits on it so `cache_fill` strictly follows ring population; **DERIVED** from `internal-ops.cu`, `ggml-backend-meta.cpp`).
- **Boot-once anonymous DDR4 cold pool:** `N=16-32` separate fds read GGUF once in `64-128 MiB` chunks into `MAP_ANONYMOUS` DDR4 + VRAM, `POSIX_FADV_DONTNEED` per chunk, then close the GGUF fd. Assert **`gguf_fd_closed == true`** and **`gguf_post_boot_read_bytes == 0`** via fd-level counter plus `/proc/<pid>/io` `rchar` delta (FUSE `read_bytes` reports `0`; **MEASURED**).
- **Regimes:** A (`p2p_matrix==true`) graphed `TP=2` P2P AR (`6.27-9.06 us`; **MEASURED**); B prefill uses FP16 `hmma`, FP32 accum, zero-D2D 1-pass read + static first-N (`0..n_hot-1`) expert pinning (**DOCUMENTED**; prefill-router-histogram hot-bank seeding is **GAP**, deferred to v2); C (`p2p_matrix==false`) stays `TP=2` via SHM NCCL (`+26.18 us/AR`; **MEASURED**) bounded by `bar(AR) = floor(80*12.5/(12.5+AR*0.02618))` (**DERIVED**). Bans: host `cudaEventSynchronize` in `META` Split 1, GPU spin-poll mailboxes, 4-vCPU AVX2 matvec fallback, hot-slot eviction for cold staging, tiny subgraph islands, per-miss graph recapture.

## 2. Unified Config & Capacity Ledger

`configs/hardware/t4x2.json`: ECC-on `14,911 MiB/GPU` (**MEASURED**), `vram_safety_headroom_mib=1024` -> **Full guard `13,887 MiB/GPU`** (`DERIVED`), **`engine_cap20_guard_mib=9600`** (Cap20), **`ring_min_mib=128`**, **`pinned_hard_cap_mib=3072`**, dual GDDR6 `554.93 GB/s` (**MEASURED**), cgroup RAM `30,720 MiB` (**DOCUMENTED**). Suite `experimental_vram_bar_mib=13887`.

| Cell | Accounted VRAM layout vs binding guard | Peak/budget VRAM/GPU | Host RAM & pin | Rule-4 tag |
|---|---|---|---|---|
| **TP=2 Fixed (example workload)** | Sharded trunk `610` + mirrored trunk `1,178` + KV/GDP `88` + CUDA/NCCL/scratch `950` = **`2,826 MiB`/GPU** (**DERIVED**) | `2,826 <= 13,887` (**DERIVED**) | `token_embd` `1,536` + runtime `1,792` MiB (**DOCUMENTED/ESTIMATE**) | **DERIVED** |
| **Full (`13,887 MiB`/GPU)** | Fixed `2,826` + hot routed `11,061` = `13,887 MiB`/GPU; cold routed `6,407 MiB` (**DERIVED**) | `13,887` guard; `1,024` physical headroom (**DERIVED**) | `~9.76-10.01 GiB`; pin `256` active / `<=512` ceiling (**DERIVED**) | **DERIVED** |
| **Cap20 (`9,600 MiB`/GPU)** | Fixed `2,826` + hot routed `6,774` = `9,600 MiB`/GPU; cold routed `14,981 MiB` (**DERIVED**) | `9,600` guard; `5,311` physical headroom (**DERIVED**) | `~18.13-18.38 GiB`; pin `256`/`<=512` (**DERIVED**) | **DERIVED** |
| **Pinned ring & ceiling** | `256 MiB` (`2 x 128 MiB`) bounce ring + `<=3,072 MiB` hard cap (**DOCUMENTED**) | `0` VRAM (**DERIVED**) | `<=512` steady, hard assert `<=3,072` (**DERIVED**) | **DOCUMENTED** |

Spillable-set invariant: cold pool is routed experts only; trunk, shared/latent/router/dense/`output.weight` are 100% VRAM-resident; runtime assert aborts on violation. Ledger closure: `abs(cudaMemGetInfo_peak - ledger_mib) <= 256 MiB/GPU` (**DERIVED**). Teardown `0/0 MiB` (**MEASURED** target).

## 3. Throughput Bars (`E1` Derivation) & Fail-Closed Receipt

**`E1` (`DERIVED`):** `TP=2` pure BW `4.33 GB / 554.93 GB/s = 128.1 tok/s`; realistic `sm_75` `IQ2_S` MMVQ+GDP+AR envelope **`82-97 tok/s`**. Phase-3 qualification bars (Regime A/B): **Full Decode `>= 80 tok/s`**, **Cap20 Decode `>= 60 tok/s`**, **`pp256 >= 350`**, **`pp1024 >= 750`** (`>=1,000` stretch); Regime C Full `bar(AR)` (`>=73`@40, `>=72`@48, `>=70`@68 ARs/tok); Phase 2 interim `pp1024 >= 650` (**DERIVED**). `v0` `-sm layer` example workload `33.89` Full / `128.74` `pp256` / `175.56` `pp1024` (**MEASURED**).

`receipt["ok"] == true` **IFF ALL 9** clauses pass (fail-closed, `--phase-profile phase2|phase3`):
1. **Parity:** CPU FP32-accum governs (`>=256` greedy tokens x 3 prompts); exact IDs required when `top1-top2 margin >= 0.05`; mismatches only at `margin < 0.05` with `--dump-layer` tie-only proof (`rel_L2 <= 1e-2`, `max_abs_lp <= 0.02` Full / `<= 0.10` Cap20). Parity fail voids all perf PASS.
2. **Zero post-boot GGUF I/O:** `gguf_fd_closed == true` AND `gguf_post_boot_read_bytes == 0`.
3. **Cgroup safety:** `oom_kill == 0` and `memory.stat` (`anon+file+peak`) `<= 30,720 MiB`.
4. **VRAM/ledger closure:** peak `<= 13,887` (Full) / `<= 9,600` (Cap20) MiB/GPU; ledger delta `<= 256 MiB/GPU`.
5. **Pinned ceiling:** `pinned_mib <= 512` (hard assert `<= 3,072 MiB`).
6. **Teardown:** `teardown_vram_mib == [0, 0]`.
7. **Graph/sync discipline:** `0` host syncs inside `META` GPU Split 1 (`nsys`-verified); 0-miss doorbell/host-pump overhead `<= 2%` (`<= 6 us/layer`).
8. **Real counters:** `sync_counter`, `graph_recapture_count`, `spilled_expert_cpu_fallback_count == 0`, `hot_eviction_on_miss_count == 0`, CUDA-event `exposed_h2d_ms` all present and unwired/missing = FAIL.
9. **Profile bars met:** else structured `IMPOSSIBLE.md` entry (`Status`, 3-way diagnosis, goal, failing check + receipt path, `nsys <= 5%` residual, next try); never pre-seeded.

## 4. Gates & Guardrails

`tests/doc_lint_test.go` (`TestDesignDocLint`/`TestDesignDocNoDeadRefs`) enforces byte cap `<= 8,192 B`, Rule-4 labels, zero ephemeral `/tmp/<path>` citations, zero stale phrases, zero dead deleted-script references, and exact `t4x2.json` / generated-header numeric parity. `tests/engine_hygiene_test.go` (`TestNoLegacyPagingHooks`) pre-lands the Phase 3 deletion guard for legacy `v0` hooks. Oracles live in `t4x2-kaggle-engine/oracles/*.json`; parity/teardown gates bind to `configs/hardware/t4x2.json`.
