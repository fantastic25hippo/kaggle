# Kaggle `2× NVIDIA Tesla T4` (`sm_75`) Hardware Reference

Permanent, strictly hardware-only reference for Kaggle `GPU T4 x2` sessions. Sources: [KAGGLE_DISCOVERY_LOG.md](../KAGGLE_DISCOVERY_LOG.md), [2026-12-24-discovery.md](../2026-12-24-discovery.md), [GRIEVANCES.md](../GRIEVANCES.md), [configs/hardware/t4x2.json](../configs/hardware/t4x2.json), [configs/suites/interactive-coding.json](../configs/suites/interactive-coding.json), and `2026-12-26` Lab-Sweep receipts. Evidence labels follow `AGENTS.md` Rule 4 (`MEASURED`, `DOCUMENTED`, `ESTIMATE`, `DERIVED`, `GAP`).

---

## 1. Silicon, Memory, Clocks, Power & ECC

| Metric | Value | Label | Notes |
| --- | --- | --- | --- |
| GPUs / Architecture | `2 × NVIDIA Tesla T4` (`sm_75`, Turing) | `DOCUMENTED` | `cuda_visible_devices: "0,1"` |
| VRAM per GPU | `14,911 MiB` (`14.56 GiB`) | `MEASURED` | ECC-on usable VRAM (`configs/hardware/t4x2.json`) |
| Total VRAM (2× GPU) | `29,822 MiB` (`29.12 GiB` / `31.27 GB`) | `DERIVED` | `2 × 14,911 MiB` |
| VRAM Safety Headroom / Experimental Bar | `1,024 MiB`/GPU safety; `<= 13,887 MiB`/GPU experimental bar | `DOCUMENTED` | `configs/hardware/t4x2.json`, `configs/suites/interactive-coding.json` |
| Realistic Usable Weight VRAM (dual) | `~26–27 GiB` | `ESTIMATE` | After `1,024 MiB`/GPU safety headroom and runtime buffers |
| Idle VRAM Tolerance | `<= 256 MiB`/GPU | `DOCUMENTED` | Teardown hygiene bar (`configs/hardware/t4x2.json`) |
| TDP / Power Cap | `70.0 W` (`0x4` SW cap) | `MEASURED` | Steady `61.5–69 W` (`MEASURED`); transient `dmon` spikes up to `107 W` (`MEASURED`) |
| Thermals | Steady `66–70°C`; peak `76°C` | `MEASURED` | Zero mutual throttling under sustained dual load |
| SM Clock | Max `1,590 MHz`; droops to `1,018–1,320 MHz` under sustained load | `MEASURED` | **70 W power-cap throttled, NOT thermal-throttled** |
| Memory Clock | Locked at `5,000 / 5,001 MHz` | `MEASURED` | Holds locked while SM clock droops under load |
| ECC Mode | `Enabled` (`ecc_mode_current: Enabled`) | `MEASURED` | Locked on both T4s; consumes `~13.3%` of theoretical bandwidth (`DERIVED`) |
| Theoretical GDDR6 Bandwidth | `320 GB/s`/GPU (`640 GB/s` dual) | `DOCUMENTED` | Non-ECC raw GDDR6 ceiling |
| Pure-Read GDDR6 Bandwidth (ECC-on) | `277.4 GB/s`/GPU; `554.93 GB/s` dual | `MEASURED` | `86.7%` of theoretical `640 GB/s` (`DERIVED`); `configs/hardware/t4x2.json` |
| Device-to-Device (D2D) Copy (ECC-on) | `240.71–242.9 GB/s` solo; `484.35 GB/s` dual | `MEASURED` | **Discrepancy:** `240.71 GB/s` in §2 (`2026-12-23`); `242.9 GB/s` solo / `484.35 GB/s` dual in `2026-12-26` sweep |
| FP16 Tensor Core Peak (dual, 70 W) | `78.07 TFLOPS` (`C16F`); `65.39 TFLOPS` (`C32F`) | `MEASURED` | `configs/hardware/t4x2.json` |
| `4096³` FP16 GEMM | `25.06 TFLOPS` solo → `42.01` dual peak / `41.95 TFLOPS` sustained `15 s` | `MEASURED` | Steady `67°C`, `1320`/`1215 MHz`, `0x4` `70 W` SW cap |

- **`sm_75` BF16 & Feature Trap (`DOCUMENTED` / `MEASURED`):** Turing `sm_75` has **no native BF16 Tensor Cores** (nor `cp.async` or `fp8`), yet `torch.cuda.is_bf16_supported()` returns **`true`** on `torch 2.11.0+cu130` (`MEASURED`). Always force `FP16` explicitly; never gate dtype selection on `is_bf16_supported()`.

---

## 2. Driver, CUDA, ABI & Build/Profiler Gotchas

| Component | Value / Status | Label | Notes |
| --- | --- | --- | --- |
| NVIDIA Driver | `580.178.04` | `MEASURED` | `2026-12-23` through `2026-12-28` |
| CUDA Toolkit / Runtime | `13.0.88` | `MEASURED` | `libcudart.so.13`, `libcublas.so.13`, `libcublasLt.so.13` |
| NCCL | `libnccl2 2.28.3+cuda13.0` | `MEASURED` | `libnccl.so.2` + `/usr/include/nccl.h` |
| Binary / Host ABI | `GLIBC_2.38` (host Ubuntu `GLIBC 2.39`); `GLIBCXX_3.4.32` | `MEASURED` | Zero missing shared libs when `LD_LIBRARY_PATH` is intact |
| Host CPU | `4`-core Xeon @ `2.00 GHz` (`AVX`/`AVX2`/`FMA`/`F16C`) | `MEASURED` | No AVX-512 |
| `nsys` (`2025.3.1`) | OK (`rc=0`) | `MEASURED` | Note CSV preambles; large traces may exceed `4 MiB` WS frame ceiling |
| CUPTI | OK (`2` events) | `MEASURED` | Functional inside Kaggle `T4 x2` containers |
| CUDA Graphs | OK (`0.161 ms` launch baseline) | `MEASURED` | Supported on `sm_75` |
| CUDA VMM | OK (`true`) | `MEASURED` | Virtual memory management supported |
| `ncu` (Nsight Compute) | **BLOCKED** (`ERR_NVGPUCTRPERM`, `rc=1`) | `MEASURED` | Hardware perf counters disabled on Kaggle VMs |

- **`LD_LIBRARY_PATH` preservation (`MEASURED`):** Preserve `/usr/local/nvidia/lib64` — `libcuda.so.1` lives there. Stripping it causes `rc=127`.
- **Missing CUDA driver stub (`MEASURED`):** Live Kaggle T4 VMs lack `/usr/local/cuda/lib64/stubs/libcuda.so` (empty stubs directory). Builds linking `CUDA::cuda_driver` must point to `/usr/local/nvidia/lib64/libcuda.so.1` (or `/usr/local/cuda-13.0/compat/libcuda.so*`).
- **Build portability & VM requirement (`MEASURED` / `DOCUMENTED`):** Kaggle CPU VMs have **no `nvcc`** — CUDA builds require a GPU VM. Set `GGML_NATIVE=OFF` if sharing compiled binaries with Colab (`AVX`/`AVX2`/`FMA`/`F16C`). Persist compiled binaries immediately after linking, never gated on downstream test pass.
- **`nvidia-smi` `580.178.04` quirks (`MEASURED`):**
  - Use `clocks.current.memory`, `clocks.max.memory`, and `clocks_event_reasons.*` (`clocks.*.mem` and `clocks_throttle_reasons.*` fail or return empty).
  - CUDA 13.0 `nvidia-smi dmon` adds `jpg`/`ofa` columns — parse by header name, never fixed column index.

---

## 3. Interconnect, P2P & NCCL Behavior

| Metric | Value | Label | Notes |
| --- | --- | --- | --- |
| Topology (`GPU0 <-> GPU1`) | `PHB` | `MEASURED` | Half-duplex shared PCIe Gen3 x16 bridge |
| Pinned Host-to-Device (H2D) | `12.34 GB/s` | `MEASURED` | PCIe Gen3 x16 host-to-GPU ceiling |
| P2P (`GPU0 <-> GPU1`) Unidirectional | `9.89 GB/s` | `MEASURED` | Consistent across §2 (`2026-12-23`) and `2026-12-26` sweep |
| P2P (`GPU0 <-> GPU1`) Bidirectional | `9.89 GB/s` (§2) / `13.22 GB/s` (`2026-12-26` sweep) | `MEASURED` | **Discrepancy:** §2 (`2026-12-23`) measured `9.89 GB/s` uni & aggregate bidir on half-duplex `PHB`; `2026-12-26` Lab-Sweep measured `13.22 GB/s` bidir |
| One-Way `GPU0 -> GPU1` Handoff | `16 MiB = 1.73 ms`; `64 MiB = 6.81 ms`; `256 MiB = 27.18 ms` | `MEASURED` | Coarse pipeline handoffs incur low overhead |
| Default NCCL (`4 KiB` AllReduce) | `32.45 µs`/round (`4` SHM / `0` P2P) | `MEASURED` | Routes over shared memory (`SHM`) by default |
| Direct-P2P NCCL (`4 KiB` AllReduce) | `6.27 µs`/round (`4× via P2P` / `0` SHM) | `MEASURED` | Forced via `NCCL_P2P_LEVEL=SYS` + `NCCL_SHM_DISABLE=1`; `5.18×` latency cut (`DERIVED`: `32.45 / 6.27`) |

- **Boot-time P2P variance (`MEASURED`):** `p2p_matrix` varies across fresh Kaggle VMs — observed states include `[[true,true],[true,true]]`, `[[true,false],[false,true]]`, and `[[false,false],[false,false]]`. Always probe peer access at boot rather than assuming P2P availability.
- **NCCL transport rule (`MEASURED` / `DOCUMENTED`):** Forcing `NCCL_P2P_LEVEL=SYS` + `NCCL_SHM_DISABLE=1` switches transport from SHM to direct P2P and cuts `4 KiB` AllReduce latency `5.18×` (`DERIVED`), but real-world end-to-end effect is workload-dependent. Always A/B test interleaved before enabling globally.

---

## 4. Host RAM, Pinned-Memory Cap & Disk (`fuse.gcsfuse`) Constraints

| Resource | Value | Label | Notes |
| --- | --- | --- | --- |
| vCPUs | `4` vCPUs | `MEASURED` | Xeon @ `2.00 GHz` |
| Physical Host RAM | `31.346 GiB` (`32,098 MiB`) | `MEASURED` | **Discrepancy:** physical RAM reported as `31.346 GiB` (§2) / `32,098 MiB` (§7.3) vs lower cgroup ceiling |
| Cgroup RAM Ceiling | `30,720 MiB` (`30.0 GiB`) | `MEASURED` | Hard container limit (`configs/hardware/t4x2.json`) |
| Usable Host RAM | `~25 GiB` (`25,600 MiB`) | `DERIVED` | `30,720 MiB` ceiling minus `5,120 MiB` OS/OOM headroom (`configs/hardware/t4x2.json`) |
| `cuda_pinned_max_mib` | `4,096 MiB` (`4 GiB`) | `MEASURED` | Hard CUDA pinned host-memory allocation cap |
| `rlimit_memlock_bytes` | `8,388,608 B` (`8 MiB`) | `MEASURED` | Hard OS `mlock` ceiling |
| `/dev/shm` | `14.0 GiB` | `MEASURED` | Separate `tmpfs` mount |
| `/tmp` (container scratch) | `57.6 GiB` (root `overlay`) | `MEASURED` | Sequential write speed `0.22 GB/s` (`MEASURED`) |
| `/kaggle/working` | `19.502 GiB` | `MEASURED` | Separate egress mount (`<= 19.5 GiB` cap) |

- **Pinned-memory constraint for tiered engines (`MEASURED` / `DOCUMENTED`):** Engines cannot pin `25 GiB` via `cudaHostAlloc` or `mlock` due to `cuda_pinned_max_mib = 4,096 MiB` and `rlimit_memlock_bytes = 8 MiB`. Use a `<= 4 GiB` pinned staging ring or chunked async DMA from pageable host RAM.
- **CPU vs PCIe rule (`MEASURED` / `DOCUMENTED`):** `4` vCPUs with AVX2 are far slower than PCIe Gen3 (`~10.8–12.34 GB/s` pinned H2D). Stream cold GPU misses to GPU scratch rather than falling back to CPU matvec.
- **`/kaggle/input` (`fuse.gcsfuse`) behavior (`MEASURED`):**
  - Backed by `fuse.gcsfuse` (`read_bytes=0`).
  - **Mount mode discrepancy:** Reported as both `0444` (§7.4) and `0666` (`GRIEVANCES.md`) read-only/non-executable across sessions — always stage executables into `/tmp` with `chmod +x`.
  - Cold single-fd read: `282.07 MiB/s` (`~282 MiB/s`).
  - **Shared-fd `pread` hangs/stalls** on `fuse.gcsfuse` — always open **separate per-worker `os.open` fds**.
  - Parallel cold read (`N=32` separate per-worker `os.open` fds): `985–1,032 MiB/s` (`2.292×` speedup vs single-fd).
  - `posix_fadvise(WILLNEED)` is a no-op (`0.0061%` effect).
  - Warm/cached reads: `1,324.63–3,093.25 MiB/s` sequential, `912.56–1,014.88 MiB/s` random `4K`, `5,359.13–6,477.82 MiB/s` random `256K`.

---

## 5. Session & Benchmarking Operational Constraints

- **Interactive Draft Session idle cutoff (`MEASURED`):** `~40 min`. `GET /api/kernels` REST pings return `HTTP 200` until expiry and do **not** reset the idle timer.
- **Account quotas (`DOCUMENTED`):**
  - GPU: **`45 hrs/wk`** (`30` base + `15` Google AI Pro / Colab Pro bonus).
  - TPU: **`20 hrs/wk`**.
  - Private mountable storage: **`429.5 GB`** (`214.75 GB` Private Datasets + `214.75 GB` Private Models).
- **Benchmarking & teardown hygiene (`DOCUMENTED`):**
  - Run **interleaved A/B pairs** to defeat intra-session performance drift.
  - Verify clean teardown after every run: `VRAM <= 256 MiB`/GPU (`configs/hardware/t4x2.json`) and clean `ps` (no orphan engine or `dmon` processes).
- **Open hardware/transport `GAP`s (`GAP`):**
  1. `GGML_CUDA_NCCL=OFF` internal P2P AllReduce vs NCCL on `4–8 KiB` messages.
  2. Isolated CUDA Graphs enabled vs disabled on custom kernels.
  3. Jupyter kernel WebSocket `execute_request` `45-min` idle-reset soak.
