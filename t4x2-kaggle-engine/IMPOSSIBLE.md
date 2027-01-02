# IMPOSSIBLE — `T4x2-kaggle-engine` v1

- Status: PENDING_V2_LIVE_REQUALIFICATION (`DOCUMENTED`, v1 Run 4 failed Phase 3 bars; self-imposed 4-run / 2.5 GPU-hour session cap replaced with tracked Kaggle 30 GPU-hours/week quota in `internal/qualify/budget.go`; teardown and official Kaggle Jupyter REST shutdown verified)
- Diagnosis: missing-check + v1-software-ceilings (`DERIVED`: raw live sub-invariants measured, machine predicate 3/9 PASS (clauses 2, 5, 6), Run 4 throughput bars failed under v1 static `prefix_0_n_hot`, single-pass decode, unbatched `B>1` cold AllReduces, and `f32` NCCL `RING_LL` ceilings — all four ceilings removed in v2 `t4x2_tp_moe_cache.patch`, pending live 2x T4 re-qualification)
- Model/Harness: NemoChonk-Nano-95B-A7B-IQ2_S (`DOCUMENTED`, target workload example; engine core remains model-agnostic) / `t4x2_tp_moe_cache` + `t4x2_traps_a1_c.patch` + `t4x2_tp_moe_cache.patch` on pinned `llama.cpp @ 7635c1fd`, live `2x Tesla T4` (`sm_75`, `PHB`, Regime A/B `p2p=true`; `MEASURED`)
- Goal: Phase 3 qualification bars on `2x T4` (`sm_75`): Full Decode `>= 80 tok/s`, Cap20 Decode `>= 60 tok/s`, `pp256 >= 350 tok/s`, `pp1024 >= 750 tok/s`, with all 9 `receipt["ok"]` clauses PASS (`DOCUMENTED` locked blueprint)
- Exact Failing Check + Receipt Path: clause 9 throughput bars FAIL in both `t4x2-kaggle-engine/bench/run3_phase2_receipt.json` (Phase 2: Full decode `31.94/32.08/31.77`, Cap20 `28.72/29.41/29.52`, `pp256=170.7`, `pp1024=271.1`, interim `pp1024>=650` FAIL) and `t4x2-kaggle-engine/bench/run4_phase3_receipt.json` (Phase 3: Full decode `34.03/33.86/33.46`, Cap20 `31.37/31.49/31.70`, `pp256=164.1`, `pp1024=258.0`; `receipt_ok=false`; machine-evaluated `internal/qualify.EvaluateReceiptOK` = 3/9 clauses PASS (clauses 2, 5, 6 PASS; clauses 1, 3, 4, 7, 8, 9 FAIL: clause 1 prefix-64 measured <256 required, clause 3 `memory.peak` 30,720 MiB leaves <5,120 MiB headroom (Run 3 omits it), clause 4 `ledger_mib` not emitted live, clause 7 inline host_call overhead not measured in server receipts (Phase 0.5b spike 1.924 us/layer measured separately), clause 8 `counters_wired=false` (Run 3/4 binary emitted literal 0/0.000 constants), clause 9 throughput bars FAIL)); stop decisions now track Kaggle's actual 30 GPU-hours/week quota (`receipt["gpu_budget"]`, `DOCUMENTED`)

## Live-Verified PASS Invariants (`MEASURED`)

| Invariant | Verified value | Evidence / receipt |
|---|---|---|
| Phase 0.5b zero-callback host pump | `1.924 us/layer`, `1.950%` median (Run 1a `1.924/4.456/1.160 us`, median PASS; `0` `cudaLaunchHostFunc`, `0` SM spin-poll) via fused `cache_assign` + `cuStreamWaitValue32` | `t4x2-kaggle-engine/bench/run1a_phase05b_spike_receipt.json` |
| `META` graph/sync discipline | `host_syncs_in_meta_split1=0`, `sync_counter=0`, `graph_recapture_count=0`, `cudaLaunchHostFunc=0`, `cudaGraphLaunch` `-57.7%` (`48,888 -> 20,664`) | Run 3 / Run 4 receipts |
| Boot-once cold pool | `17.9 s` direct-to-VRAM + cold-only DDR4 split (`N=32` fd `pread`, `27.86 GB` at `100%`), `gguf_fd_closed=1`, `fd_gguf_count=0`, `rchar_delta_post_workload=0`, `gguf_post_boot_read_bytes=0` | Run 3 / Run 4 receipts |
| Memory safety | peak VRAM Full `13,525 <= 13,887` MiB, Cap20 `9,307 <= 9,600` MiB (`MEASURED`); `pinned_mib=258.0 <= 512` (hard cap `3,072`); `oom_kill_delta=0`; `memory_peak_bytes=32212254720` = `30,720 MiB` cgroup cap exactly (clause 3 FAIL: <`5,120 MiB` headroom) | Run 4 receipt |
| Cache policy | `hot_eviction_on_miss_count=0`, `spilled_expert_cpu_fallback_count=0` (**GAP**: Run 3/4 binary constants; real counters wired post-Run-4, live re-measure **GAP** at quota cap), `exposed_h2d_ms=0.0` (**GAP**: constant `0.000` from Run 3/4 binary; real `exposed_h2d_ns` wiring landed post-Run-4 in `t4x2_tp_moe_cache.patch`) | Run 3 / Run 4 receipts |
| Parity | `64/64` exact greedy x3 prompts on Full & Cap20 (prefix-64; `p2_math` EOS at 81 tok), `first_diff=-1`, `max_abs_lp_diff_prefix64` Full `0.056623 / 0.103533 / 0.027370` | Run 4 receipt |
| AllReduce reduction | `-57.2%` `f32` ARs (`50,928 -> 21,808`); fused local `routed+shared` pre-AR = `42.6 ARs/tok` (`DERIVED`) | Run 3 / Run 4 receipts |
| Legacy hook deletion | legacy `-lm mmap` spillover / `T4X2_DONTNEED` / `T4X2_POST_WARMUP_DONTNEED` / `T4X2_PINNED_STAGE` / `DIRECT_IO` removed; `test_check_no_legacy_paging_hooks.sh` PASS (since replaced by `tests/engine_hygiene_test.go`) | Run 4 receipt |

## `nsys <= 5%` Residual Waterfalls (`MEASURED`)

| Run | Total GPU time | `h2d_cachefill` | `compute` | `comm` | `gdn_fa_norm` | `residual_other` | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| Run 3 Phase 2 (`run3_phase2_receipt.json`) | `19,846.969 ms` | `12,378.361 ms` (`62.37%`) | `2,628.247 ms` (`13.24%`) | `3,427.833 ms` (`17.27%`) | `508.89 ms` (`2.56%`) | `903.637 ms` (`4.55%`) | `<= 5%` PASS |
| Run 4 Phase 3 (`run4_phase3_receipt.json`) | `19,033.532 ms` | `13,147.517 ms` (`69.08%`, `11,892` inst; incl. boot H2D + `cache_fill 2,912x avg 569.3 us = 1,657.8 ms`) | `2,608.162 ms` (`13.70%`, `33,732` inst) | `1,966.164 ms` (`10.33%`, `22,304` inst) | `513.399 ms` (`2.70%`, `7,028` inst) | `798.290 ms` (`4.19%`, `14,418` inst) | `<= 5%` PASS |

Exact physics bottlenecks (`DERIVED` from measured waterfalls + counters):
- **Decode:** `~27-30` cold misses/tok caused by static `0..276` expert-ID ordering (`hot_slots_per_layer=276`, `n_cold=235` Full / `366` Cap20) = `~30 MB/tok` PCIe Gen3 H2D at `12.34 GB/s` plus CPU `memcpy` behind `cuStreamWaitValue32` + `cache_fill 1,657.8 ms`, producing `29.39-29.89 ms/tok` (`33.46-34.03 tok/s`, Full) and `31.37-31.70 tok/s` (Cap20).
- **Prefill:** `496x` `nccl bf16` AR at `2.2883 ms` avg = `1,135.0 ms` (`MEASURED`/`DERIVED`), plus cold streaming and `2,608.162 ms` `sm_75` compute -> `pp256=164.1`, `pp1024=258.0 tok/s` vs `350` / `750` bars.

## Next Time Try (v2 Hypotheses, `GAP`)

1. Offline/online router-frequency hot-set permutation and prefill-to-decode seeding so the active hot bank matches the actual expert-ID distribution, cutting `~27-30` cold misses/tok.
2. Fuse `B>1` `stage_cold` passes to reduce `496x` `bf16` AllReduces per prefill to `<= 28` per prompt.
3. Double-buffered cross-layer H2D prefetch overlapping `cache_fill` with Phase A hit + shared-expert compute to hide PCIe Gen3 latency.
4. Speculative decoding once base decode exceeds `55-65 tok/s`; re-run qualification only after one or more of (1)-(3) is implemented and `<= 4` fresh-run quota is authorized.

## Teardown & Official Kaggle Jupyter REST Shutdown (`MEASURED`)

`vm_vram_mib=[0, 0]`, `vm_llama_dmon_procs=0`, `kgrun_stop={stopped: true, vram_used_mib: [0, 0], health_down: true, stopped_proxy: true}`, `local_kgrun_procs_after_stop=0`, `notebook_shutdown_http={kernels_get_status: 200, kernels_count: 1, delete_statuses: [204], shutdown_status: 200}` (`t4x2-kaggle-engine/bench/run4_phase3_receipt.json`).
