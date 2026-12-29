# Grievances

- 2026-12-26: Offline `go test ./...` overwrote `$XDG_RUNTIME_DIR/kgrun.url` with a mock loopback URL, blocking PR5 live pre-flight; fixed by isolating `KAGGLE_JUPYTER_URL`/`KGRUN_URL_FILE`/`XDG_RUNTIME_DIR` in test helpers.
- 2026-12-26: `/kaggle/input` engine binary can be non-executable (`0666`/read-only mount, `MEASURED`); fixed by staging into `/tmp/kgrun/bin` with `chmod +x` fallback.
- 2026-12-26: Orphan `dmon` process kept a stale `dmon.log` across runs (`MEASURED`); fixed by killing/verifying `dmon` on teardown and resetting stale log on boot.
- 2026-12-26: JWS `execute_reply` can arrive before final `iopub` stream/idle, truncating stdout (e.g. `boot.json`; `MEASURED`); fixed by waiting for both matching reply and idle.
- 2026-12-26: `nsys` 2025.3.1 CSV preambles + `11 MB` trace exceeded the `4 MiB` WS frame ceiling, and standard-base64 `/` collided with `SecretURL.Scrub` (`MEASURED`); fixed with preamble scanner + URL-safe chunked gzip+base64 transfer.
- 2026-12-26: Undescribed `search_symbol.scope` schema caused `"package auth"` vs `"auth"` (`29/30`, `MEASURED`); documented schema description while keeping strict exact evaluator, and added post-bench `dmon` refresh so `gpu.json` reflects active inference.
- 2026-12-27: `kgrun stop --json` hung for `9m50s` when remote `llama-server` was already stopped (`MEASURED`); root cause was unbounded context/health-probe wait and missing PID-absent fast-path; fixed with hard `<= 30s` stop timeout, `3s` health-probe timeout, WS upgrade cancellation, and PID-absent fast-path.
- 2026-12-28: `isKgrunPID` only matched exact `kgrun` comm/cmdline, missing prefixed `kgrun-*` processes; fixed with `isKgrunName` prefix check in slice-a `9f623fb` (PR #25 follow-up).
- 2026-12-28: READY failure diagnostics dropped engine stderr context and `/usr/local/nvidia/lib64` could be absent from `LD_LIBRARY_PATH`; fixed by broadening `collect_stderr_tail` grep and prepending `/usr/local/nvidia/lib64` in slice-a `9f623fb`.

## Open
- 2026-12-28: Muse-Glimmer `dflash` draft with `-sm tensor` aborts at startup (`exit -6`, `GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_0)` in `ggml-backend-meta.cpp:587`, `MEASURED`); workaround: keep `draft-dflash` OFF (`-sm layer` reaches `16.77 tok/s`, beating Rung 2 layer baseline `14.17` and tensor P2P run `12.70` but below `supp_muse_default` `19.24` and Phase 1 tensor `18.434`; split-mode/NCCL/startup confounds noted); upstream fix is `GAP`.
- 2026-12-29: `llama.cpp @ 7635c1fd` `llama_moe_cache` throws unconditionally under `--split-mode tensor` (`MEASURED`), forcing serial `-sm layer` `277.4 GB/s` solo ceiling on spilled NemoChonk despite `99.48%` hit rate (`MEASURED`); upstream fix is `GAP`.
- 2026-12-29: `LLAMA_MOE_CACHE_DIRECT_IO=1` bypasses Linux's `~26.5 GiB` free DDR4 page cache on Kaggle `/tmp` overlayfs (`DOCUMENTED`), dropping cold H2D to `0.436 GB/s` (`28x` below PCIe, `MEASURED`/`DERIVED`) unless replaced by `T4X2_PINNED_STAGE=1` + one-shot `T4X2_POST_WARMUP_DONTNEED=1` (`MEASURED`).
- 2026-12-29: `posix_fadvise(DONTNEED)` / `-lm none` on `/kaggle/input` (`fuse.gcsfuse`) evicts page cache and drops single-fd reload throughput to `~25 MB/s` (`~15 min` load, `MEASURED`); upstream/fuse-safe fix is `GAP`.
