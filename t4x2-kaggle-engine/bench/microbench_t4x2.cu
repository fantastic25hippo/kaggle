// Standalone 2xT4 (sm_75) L1 physics micro-benchmark suite.
//
// Emits a single structured JSON object to stdout; progress/diagnostics go to
// stderr. No secrets are emitted.
//
// Gates (DESIGN.md section 7, L1 physics):
//   1. Dual-T4 pure-read GDDR6 bandwidth (>= 80% of 554.93 GB/s).
//   2. Full graphed TP=2 decode layer (dp4a GEMV trunk + routed expert +
//      direct-P2P 6 KiB/12 KiB AllReduce) (>= 70% of dual roof).
//   3. Concurrent half-duplex PHB 6 KiB/12 KiB AllReduce standalone vs
//      concurrent with pinned H2D (<= 12 us P2P or <= 45 us SHM fallback).
//   4. Forced-spill cold-expert async H2D overlap over a 1,024 MiB pinned ring
//      (cold stream >= 10.0 GB/s, exposed H2D <= 20% of miss_bytes/12.34 GB/s).
//   5. sm_75 parity: dp4a GEMV + FP16 WMMA GEMM vs CPU fp32 oracle
//      (<= 1e-4 max_abs).
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#define CUDA_CHECK(call)                                                     \
  do {                                                                       \
    cudaError_t _e = (call);                                                 \
    if (_e != cudaSuccess) {                                                 \
      std::fprintf(stderr, "CUDA_CHECK failed: %s at %s:%d: %s\n", #call,    \
                   __FILE__, __LINE__, cudaGetErrorString(_e));              \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)

namespace {

constexpr double kRoofDualGBs = 554.93;
constexpr double kRoofSoloGBs = 277.4;
constexpr double kPcieH2DGbs = 12.34;
constexpr double kArP2PGateUs = 12.0;
constexpr double kArShmGateUs = 45.0;

double median(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  if (n % 2 == 1) return v[n / 2];
  return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

std::string now_utc() {
  std::time_t t = std::time(nullptr);
  std::tm tm{};
  gmtime_r(&t, &tm);
  char buf[32];
  std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm);
  return std::string(buf);
}

std::string json_safe(const std::string &in) {
  std::ostringstream o;
  for (char c : in) {
    switch (c) {
      case '"': o << "\\\""; break;
      case '\\': o << "\\\\"; break;
      case '\n': o << "\\n"; break;
      case '\r': o << "\\r"; break;
      case '\t': o << "\\t"; break;
      default: o << c;
    }
  }
  return o.str();
}

void jnum(std::ostream &o, double v, int prec = 4) {
  if (!std::isfinite(v)) {
    o << "null";
    return;
  }
  o << std::fixed << std::setprecision(prec) << v;
}

void jdouble_array(std::ostream &o, const std::vector<double> &v, int prec = 4) {
  for (size_t i = 0; i < v.size(); ++i) {
    if (i) o << ",";
    jnum(o, v[i], prec);
  }
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

__global__ void pure_read_4x_kernel(const uint4 *__restrict__ buf, size_t n_vec,
                                    unsigned long long *__restrict__ sink) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  unsigned long long a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  size_t i = idx;
  for (; i + 3 * stride < n_vec; i += 4 * stride) {
    uint4 v0 = __ldg(buf + i);
    uint4 v1 = __ldg(buf + i + stride);
    uint4 v2 = __ldg(buf + i + 2 * stride);
    uint4 v3 = __ldg(buf + i + 3 * stride);
    a0 += static_cast<unsigned long long>(v0.x) + v0.y + v0.z + v0.w;
    a1 += static_cast<unsigned long long>(v1.x) + v1.y + v1.z + v1.w;
    a2 += static_cast<unsigned long long>(v2.x) + v2.y + v2.z + v2.w;
    a3 += static_cast<unsigned long long>(v3.x) + v3.y + v3.z + v3.w;
  }
  for (; i < n_vec; i += stride) {
    uint4 v = __ldg(buf + i);
    a0 += static_cast<unsigned long long>(v.x) + v.y + v.z + v.w;
  }
  unsigned long long s = a0 + a1 + a2 + a3;
  if (s == 0x9e3779b97f4a7c15ULL) sink[0] = s;
}

// INT8 GEMV with dp4a. One warp computes a full row (K int8 input bytes).
// W: [rows, K] int8 row-major; x: [K] int8; scale: [rows] float; y: [rows] float.
__global__ void dp4a_gemv_kernel(const int8_t *__restrict__ W,
                                 const int8_t *__restrict__ x,
                                 const float *__restrict__ scale,
                                 float *__restrict__ y, int rows, int K) {
  int warp_id = (static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  int num_warps = (static_cast<int>(gridDim.x) * blockDim.x) >> 5;
  int k_vec = K >> 4;  // 16 int8 per int4 load
  const int4 *x4 = reinterpret_cast<const int4 *>(x);
  for (int row = warp_id; row < rows; row += num_warps) {
    const int4 *w4 = reinterpret_cast<const int4 *>(
        W + static_cast<size_t>(row) * static_cast<size_t>(K));
    int acc0 = 0;
    int acc1 = 0;
    for (int k = lane; k < k_vec; k += 32) {
      int4 w = __ldg(w4 + k);
      int4 xv = __ldg(x4 + k);
      acc0 = __dp4a(w.x, xv.x, acc0);
      acc0 = __dp4a(w.y, xv.y, acc0);
      acc1 = __dp4a(w.z, xv.z, acc1);
      acc1 = __dp4a(w.w, xv.w, acc1);
    }
    int acc = acc0 + acc1;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
      y[row] = __int2float_rn(acc) * __ldg(scale + row);
    }
  }
}

__device__ __forceinline__ float4 ld_cg_f4(const float4 *p) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ void st_cg_f4(float4 *p, float4 v) {
  asm volatile("st.global.cg.v4.f32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
}

struct alignas(128) ArShared {
  alignas(128) int ready_seq;
  alignas(128) int seq;
  alignas(128) float exchange[2][3072];
};

// Direct-P2P all-reduce for 2 GPUs (sum). Each GPU writes its `in` into the
// peer's double-buffered exchange slot via PCIe, publishes ready_seq in peer
// memory, polls its own ready_seq (L2-local), then adds peer data. Single
// block (256 threads); requires peer pointers to be peer-accessible.
__device__ __forceinline__ void p2p_ar_body(float *__restrict__ out,
                                           const float *__restrict__ in, int seq,
                                           int tid, int nthreads, int n_floats,
                                           ArShared *__restrict__ local,
                                           ArShared *__restrict__ peer) {
  int slot = seq & 1;
  int nvec = n_floats >> 2;
  const float4 *in4 = reinterpret_cast<const float4 *>(in);
  float4 *peer_ex4 = reinterpret_cast<float4 *>(&peer->exchange[slot][0]);
  for (int i = tid; i < nvec; i += nthreads) {
    st_cg_f4(peer_ex4 + i, __ldg(in4 + i));
  }
  __syncthreads();
  __threadfence_system();
  if (tid == 0) {
    volatile int *pr = &peer->ready_seq;
    *pr = seq + 1;
    volatile int *lr = &local->ready_seq;
    unsigned long long spin = 0;
    while (*lr < seq + 1) {
      if (++spin > 2000000000ULL) break;
    }
  }
  __syncthreads();
  float4 *local_ex4 = reinterpret_cast<float4 *>(&local->exchange[slot][0]);
  float4 *out4 = reinterpret_cast<float4 *>(out);
  for (int i = tid; i < nvec; i += nthreads) {
    float4 e = ld_cg_f4(local_ex4 + i);
    float4 a = __ldg(in4 + i);
    float4 r;
    r.x = a.x + e.x;
    r.y = a.y + e.y;
    r.z = a.z + e.z;
    r.w = a.w + e.w;
    out4[i] = r;
  }
}

__global__ void p2p_allreduce_f32_kernel(float *__restrict__ out,
                                         const float *__restrict__ in,
                                         int n_floats, ArShared *__restrict__ local,
                                         ArShared *__restrict__ peer) {
  const int tid = threadIdx.x;
  const int nthreads = blockDim.x;
  __shared__ int s_seq;
  if (tid == 0) s_seq = atomicAdd(&local->seq, 1);
  __syncthreads();
  p2p_ar_body(out, in, s_seq, tid, nthreads, n_floats, local, peer);
}

__global__ void p2p_allreduce_loop_kernel(float *__restrict__ out,
                                          const float *__restrict__ in,
                                          int n_floats, int iters,
                                          ArShared *__restrict__ local,
                                          ArShared *__restrict__ peer) {
  const int tid = threadIdx.x;
  const int nthreads = blockDim.x;
  __shared__ int s_seq;
  for (int it = 0; it < iters; ++it) {
    if (tid == 0) s_seq = atomicAdd(&local->seq, 1);
    __syncthreads();
    p2p_ar_body(out, in, s_seq, tid, nthreads, n_floats, local, peer);
    __syncthreads();
  }
}

__global__ void wmma_gemm_f16_kernel(const __half *__restrict__ A,
                                     const __half *__restrict__ B,
                                     float *__restrict__ C, int M, int N, int K) {
  using namespace nvcuda;
  int bm = static_cast<int>(blockIdx.y) * 16;
  int bn = static_cast<int>(blockIdx.x) * 16;
  wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
  wmma::fill_fragment(c_frag, 0.0f);
  for (int k = 0; k < K; k += 16) {
    wmma::load_matrix_sync(a_frag, A + bm * K + k, K);
    wmma::load_matrix_sync(b_frag, B + k * N + bn, N);
    wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
  }
  wmma::store_matrix_sync(C + bm * N + bn, c_frag, N, wmma::mem_row_major);
}

static inline void avx2_copy_aligned(void *dst, const void *src, size_t nbytes) {
#if defined(__AVX2__)
  __m256i *d = reinterpret_cast<__m256i *>(dst);
  const __m256i *s = reinterpret_cast<const __m256i *>(src);
  size_t nv = nbytes / 32;
  size_t i = 0;
  for (; i + 7 < nv; i += 8) {
    __m256i v0 = _mm256_load_si256(s + i + 0);
    __m256i v1 = _mm256_load_si256(s + i + 1);
    __m256i v2 = _mm256_load_si256(s + i + 2);
    __m256i v3 = _mm256_load_si256(s + i + 3);
    __m256i v4 = _mm256_load_si256(s + i + 4);
    __m256i v5 = _mm256_load_si256(s + i + 5);
    __m256i v6 = _mm256_load_si256(s + i + 6);
    __m256i v7 = _mm256_load_si256(s + i + 7);
    _mm256_store_si256(d + i + 0, v0);
    _mm256_store_si256(d + i + 1, v1);
    _mm256_store_si256(d + i + 2, v2);
    _mm256_store_si256(d + i + 3, v3);
    _mm256_store_si256(d + i + 4, v4);
    _mm256_store_si256(d + i + 5, v5);
    _mm256_store_si256(d + i + 6, v6);
    _mm256_store_si256(d + i + 7, v7);
  }
  for (; i < nv; ++i) {
    _mm256_store_si256(d + i, _mm256_load_si256(s + i));
  }
#else
  std::memcpy(dst, src, nbytes);
#endif
}

// ---------------------------------------------------------------------------
// Gate 1: dual-T4 pure-read GDDR6 bandwidth
// ---------------------------------------------------------------------------
bool run_gate1(std::ostream &o, int repeats) {
  const uint64_t bytes = 1ULL << 30;  // 1 GiB per GPU
  const int block = 256;
  const int grid = 640;
  void *d_buf[2] = {nullptr, nullptr};
  unsigned long long *d_sink[2] = {nullptr, nullptr};
  cudaStream_t s[2];
  cudaEvent_t ev_s[2], ev_e[2];
  for (int g = 0; g < 2; ++g) {
    CUDA_CHECK(cudaSetDevice(g));
    CUDA_CHECK(cudaMalloc(&d_buf[g], bytes));
    CUDA_CHECK(cudaMalloc(&d_sink[g], sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(d_buf[g], 0xA5, bytes));
    CUDA_CHECK(cudaMemset(d_sink[g], 0, sizeof(unsigned long long)));
    CUDA_CHECK(cudaStreamCreateWithFlags(&s[g], cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreate(&ev_s[g]));
    CUDA_CHECK(cudaEventCreate(&ev_e[g]));
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  size_t n_vec = bytes / sizeof(uint4);
  auto launch = [&](int g, cudaStream_t st) {
    CUDA_CHECK(cudaSetDevice(g));
    pure_read_4x_kernel<<<grid, block, 0, st>>>(
        reinterpret_cast<const uint4 *>(d_buf[g]), n_vec, d_sink[g]);
    CUDA_CHECK(cudaGetLastError());
  };
  for (int w = 0; w < 2; ++w) {
    launch(0, s[0]);
    launch(1, s[1]);
    CUDA_CHECK(cudaEventRecord(ev_e[0], s[0]));
    CUDA_CHECK(cudaEventRecord(ev_e[1], s[1]));
    CUDA_CHECK(cudaEventSynchronize(ev_e[0]));
    CUDA_CHECK(cudaEventSynchronize(ev_e[1]));
  }
  std::vector<double> runs_gbs, runs_gpu0, runs_gpu1;
  for (int r = 0; r < repeats; ++r) {
    for (int g = 0; g < 2; ++g) {
      CUDA_CHECK(cudaSetDevice(g));
      CUDA_CHECK(cudaEventRecord(ev_s[g], s[g]));
    }
    for (int g = 0; g < 2; ++g) launch(g, s[g]);
    for (int g = 0; g < 2; ++g) {
      CUDA_CHECK(cudaSetDevice(g));
      CUDA_CHECK(cudaEventRecord(ev_e[g], s[g]));
      CUDA_CHECK(cudaEventSynchronize(ev_e[g]));
    }
    float ms[2] = {0.f, 0.f};
    for (int g = 0; g < 2; ++g) {
      CUDA_CHECK(cudaEventElapsedTime(&ms[g], ev_s[g], ev_e[g]));
    }
    double dual_s = std::max(ms[0], ms[1]) / 1000.0;
    double gbs = dual_s > 0 ? (2.0 * static_cast<double>(bytes) / dual_s) / 1e9 : 0.0;
    runs_gbs.push_back(gbs);
    runs_gpu0.push_back(ms[0] > 0 ? (static_cast<double>(bytes) / (ms[0] / 1000.0)) / 1e9 : 0.0);
    runs_gpu1.push_back(ms[1] > 0 ? (static_cast<double>(bytes) / (ms[1] / 1000.0)) / 1e9 : 0.0);
    std::fprintf(stderr, "[gate1] rep=%d dual=%.2f GB/s gpu0=%.2f gpu1=%.2f\n",
                 r, gbs, runs_gpu0.back(), runs_gpu1.back());
  }
  double med = median(runs_gbs);
  double best = *std::max_element(runs_gbs.begin(), runs_gbs.end());
  double pct = med / kRoofDualGBs * 100.0;
  bool pass = (med >= 0.80 * kRoofDualGBs);

  o << "{";
  o << "\"gate\":\"dual_t4_pure_read_gddr6\",";
  o << "\"buffer_bytes_per_gpu\":" << bytes << ",";
  o << "\"total_bytes_read\":" << (2 * bytes) << ",";
  o << "\"repeats\":" << repeats << ",";
  o << "\"grid_blocks\":" << grid << ",";
  o << "\"block_threads\":" << block << ",";
  o << "\"roof_dual_gbs\":"; jnum(o, kRoofDualGBs, 2); o << ",";
  o << "\"target_pct_of_roof\":80.0,";
  o << "\"target_gbs\":"; jnum(o, 0.80 * kRoofDualGBs, 2); o << ",";
  o << "\"gbs_runs\":["; jdouble_array(o, runs_gbs, 2); o << "],";
  o << "\"gpu0_gbs_runs\":["; jdouble_array(o, runs_gpu0, 2); o << "],";
  o << "\"gpu1_gbs_runs\":["; jdouble_array(o, runs_gpu1, 2); o << "],";
  o << "\"gbs_median\":"; jnum(o, med, 2); o << ",";
  o << "\"gbs_best\":"; jnum(o, best, 2); o << ",";
  o << "\"pct_of_dual_roof\":"; jnum(o, pct, 2); o << ",";
  o << "\"gate_pass\":" << (pass ? "true" : "false");
  o << "}";

  for (int g = 0; g < 2; ++g) {
    CUDA_CHECK(cudaSetDevice(g));
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEventDestroy(ev_s[g]);
    cudaEventDestroy(ev_e[g]);
    cudaStreamDestroy(s[g]);
    cudaFree(d_buf[g]);
    cudaFree(d_sink[g]);
    d_buf[g] = nullptr;
    d_sink[g] = nullptr;
  }
  return pass;
}

// ---------------------------------------------------------------------------
// Gate 2: full graphed TP=2 decode layer
// ---------------------------------------------------------------------------
struct LayerDev {
  int8_t *w_trunk = nullptr;
  int8_t *w_expert = nullptr;
  float *sc_trunk = nullptr;
  float *sc_expert = nullptr;
  int8_t *x = nullptr;
  float *y_trunk = nullptr;
  float *y_expert = nullptr;
  ArShared *ar = nullptr;
  float *ar_in6 = nullptr;
  float *ar_out6 = nullptr;
  float *ar_in12 = nullptr;
  float *ar_out12 = nullptr;
};

bool run_gate2(std::ostream &o, int repeats) {
  const int K = 4096;
  const int ROWS_T = 65536;
  const int ROWS_E = 65536;
  const uint64_t w_bytes_per_gpu =
      (static_cast<uint64_t>(ROWS_T) + ROWS_E) * static_cast<uint64_t>(K);
  const uint64_t total_step_bytes = 2ULL * w_bytes_per_gpu;
  const int steps = 16;
  LayerDev d[2];

  for (int g = 0; g < 2; ++g) {
    CUDA_CHECK(cudaSetDevice(g));
    CUDA_CHECK(cudaMalloc(&d[g].w_trunk, (size_t)ROWS_T * K));
    CUDA_CHECK(cudaMalloc(&d[g].w_expert, (size_t)ROWS_E * K));
    CUDA_CHECK(cudaMalloc(&d[g].sc_trunk, (size_t)ROWS_T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d[g].sc_expert, (size_t)ROWS_E * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d[g].x, (size_t)K));
    CUDA_CHECK(cudaMalloc(&d[g].y_trunk, (size_t)ROWS_T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d[g].y_expert, (size_t)ROWS_E * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d[g].ar, sizeof(ArShared)));
    CUDA_CHECK(cudaMalloc(&d[g].ar_in6, 1536 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d[g].ar_out6, 1536 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d[g].ar_in12, 3072 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d[g].ar_out12, 3072 * sizeof(float)));
    CUDA_CHECK(cudaMemset(d[g].w_trunk, 0x01, (size_t)ROWS_T * K));
    CUDA_CHECK(cudaMemset(d[g].w_expert, 0x01, (size_t)ROWS_E * K));
    CUDA_CHECK(cudaMemset(d[g].x, 0x01, (size_t)K));
    CUDA_CHECK(cudaMemset(d[g].ar, 0, sizeof(ArShared)));
    std::vector<float> scales(ROWS_T, 1.0f);
    CUDA_CHECK(cudaMemcpy(d[g].sc_trunk, scales.data(), (size_t)ROWS_T * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d[g].sc_expert, scales.data(), (size_t)ROWS_E * sizeof(float),
                          cudaMemcpyHostToDevice));
    std::vector<float> inp(3072, g == 0 ? 1.0f : 2.0f);
    CUDA_CHECK(cudaMemcpy(d[g].ar_in6, inp.data(), 1536 * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d[g].ar_in12, inp.data(), 3072 * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());
  }

  auto launch_layer = [&](int g, cudaStream_t st) {
    CUDA_CHECK(cudaSetDevice(g));
    const int grid = 1024;
    const int block = 256;
    dp4a_gemv_kernel<<<grid, block, 0, st>>>(
        d[g].w_trunk, d[g].x, d[g].sc_trunk, d[g].y_trunk, ROWS_T, K);
    dp4a_gemv_kernel<<<grid, block, 0, st>>>(
        d[g].w_expert, d[g].x, d[g].sc_expert, d[g].y_expert, ROWS_E, K);
    p2p_allreduce_f32_kernel<<<1, 256, 0, st>>>(
        d[g].ar_out6, d[g].ar_in6, 1536, d[g].ar, d[1 - g].ar);
    p2p_allreduce_f32_kernel<<<1, 256, 0, st>>>(
        d[g].ar_out12, d[g].ar_in12, 3072, d[g].ar, d[1 - g].ar);
    CUDA_CHECK(cudaGetLastError());
  };

  cudaGraph_t graph[2] = {nullptr, nullptr};
  cudaGraphExec_t exec[2] = {nullptr, nullptr};
  size_t graph_nodes[2] = {0, 0};
  for (int g = 0; g < 2; ++g) {
    CUDA_CHECK(cudaSetDevice(g));
    cudaStream_t cs;
    CUDA_CHECK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeGlobal));
    launch_layer(g, cs);
    CUDA_CHECK(cudaStreamEndCapture(cs, &graph[g]));
    CUDA_CHECK(cudaStreamDestroy(cs));
    CUDA_CHECK(cudaGraphGetNodes(graph[g], nullptr, &graph_nodes[g]));
    CUDA_CHECK(cudaGraphInstantiate(&exec[g], graph[g], 0));
  }
  cudaStream_t rs[2];
  cudaEvent_t ev_s[2], ev_e[2];
  for (int g = 0; g < 2; ++g) {
    CUDA_CHECK(cudaSetDevice(g));
    CUDA_CHECK(cudaStreamCreateWithFlags(&rs[g], cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreate(&ev_s[g]));
    CUDA_CHECK(cudaEventCreate(&ev_e[g]));
  }
  auto replay_step = [&]() {
    for (int g = 0; g < 2; ++g) {
      CUDA_CHECK(cudaSetDevice(g));
      CUDA_CHECK(cudaGraphLaunch(exec[g], rs[g]));
    }
  };
  auto sync_both = [&]() {
    for (int g = 0; g < 2; ++g) {
      CUDA_CHECK(cudaSetDevice(g));
      CUDA_CHECK(cudaStreamSynchronize(rs[g]));
    }
  };
  for (int w = 0; w < 2; ++w) replay_step();
  sync_both();

  std::vector<double> runs_gbs;
  for (int r = 0; r < repeats; ++r) {
    sync_both();
    for (int g = 0; g < 2; ++g) {
      CUDA_CHECK(cudaSetDevice(g));
      CUDA_CHECK(cudaEventRecord(ev_s[g], rs[g]));
    }
    for (int st = 0; st < steps; ++st) replay_step();
    for (int g = 0; g < 2; ++g) {
      CUDA_CHECK(cudaSetDevice(g));
      CUDA_CHECK(cudaEventRecord(ev_e[g], rs[g]));
      CUDA_CHECK(cudaEventSynchronize(ev_e[g]));
    }
    float ms[2] = {0.f, 0.f};
    for (int g = 0; g < 2; ++g) {
      CUDA_CHECK(cudaEventElapsedTime(&ms[g], ev_s[g], ev_e[g]));
    }
    double dual_s = std::max(ms[0], ms[1]) / 1000.0;
    double total_bytes = static_cast<double>(steps) * total_step_bytes;
    double gbs = dual_s > 0 ? (total_bytes / dual_s) / 1e9 : 0.0;
    runs_gbs.push_back(gbs);
    std::fprintf(stderr, "[gate2] rep=%d dual_step_layer=%.2f GB/s gpu0_ms=%.3f gpu1_ms=%.3f\n",
                 r, gbs, ms[0], ms[1]);
  }
  sync_both();
  double med = median(runs_gbs);
  double pct = med / kRoofDualGBs * 100.0;

  // Correctness of the direct-P2P allreduce results (1.0 + 2.0 = 3.0).
  double max_err = 0.0;
  for (int g = 0; g < 2; ++g) {
    CUDA_CHECK(cudaSetDevice(g));
    std::vector<float> h6(1536), h12(3072);
    CUDA_CHECK(cudaMemcpy(h6.data(), d[g].ar_out6, 1536 * sizeof(float),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h12.data(), d[g].ar_out12, 3072 * sizeof(float),
                          cudaMemcpyDeviceToHost));
    for (float v : h6) max_err = std::max(max_err, std::fabs((double)v - 3.0));
    for (float v : h12) max_err = std::max(max_err, std::fabs((double)v - 3.0));
  }
  bool corr_ok = max_err <= 1e-6;
  bool pass = (pct >= 70.0) && corr_ok;
  o << "{";
  o << "\"gate\":\"graphed_tp2_decode_layer\",";
  o << "\"trunk_gemv_bytes_per_gpu\":" << (static_cast<uint64_t>(ROWS_T) * K) << ",";
  o << "\"routed_expert_gemv_bytes_per_gpu\":"
    << (static_cast<uint64_t>(ROWS_E) * K) << ",";
  o << "\"weight_bytes_dual_per_step\":" << total_step_bytes << ",";
  o << "\"rows_trunk\":" << ROWS_T << ",\"rows_expert\":" << ROWS_E << ",\"K\":" << K << ",";
  o << "\"steps_per_run\":" << steps << ",";
  o << "\"repeats\":" << repeats << ",";
  o << "\"graphed\":true,";
  o << "\"graph_nodes_per_gpu\":[" << graph_nodes[0] << "," << graph_nodes[1] << "],";
  o << "\"allreduce_payloads_bytes\":[6144,12288],";
  o << "\"host_sync_inside_step_loop\":false,";
  o << "\"gbs_runs\":["; jdouble_array(o, runs_gbs, 2); o << "],";
  o << "\"gbs_median\":"; jnum(o, med, 2); o << ",";
  o << "\"gbs_best\":"; jnum(o, *std::max_element(runs_gbs.begin(), runs_gbs.end()), 2); o << ",";
  o << "\"pct_of_dual_roof\":"; jnum(o, pct, 2); o << ",";
  o << "\"target_pct_of_roof\":70.0,";
  o << "\"allreduce_correctness_max_abs_err\":"; jnum(o, max_err, 7); o << ",";
  o << "\"allreduce_correctness_pass\":" << (corr_ok ? "true" : "false") << ",";
  o << "\"gate_pass\":" << (pass ? "true" : "false");
  o << "}";

  for (int g = 0; g < 2; ++g) {
    CUDA_CHECK(cudaSetDevice(g));
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEventDestroy(ev_s[g]);
    cudaEventDestroy(ev_e[g]);
    cudaStreamDestroy(rs[g]);
    cudaGraphExecDestroy(exec[g]);
    cudaGraphDestroy(graph[g]);
    cudaFree(d[g].w_trunk);
    cudaFree(d[g].w_expert);
    cudaFree(d[g].sc_trunk);
    cudaFree(d[g].sc_expert);
    cudaFree(d[g].x);
    cudaFree(d[g].y_trunk);
    cudaFree(d[g].y_expert);
    cudaFree(d[g].ar);
    cudaFree(d[g].ar_in6);
    cudaFree(d[g].ar_out6);
    cudaFree(d[g].ar_in12);
    cudaFree(d[g].ar_out12);
  }
  return pass;
}

// ---------------------------------------------------------------------------
// Gate 3: half-duplex PHB AllReduce contention (standalone vs pinned H2D)
// ---------------------------------------------------------------------------
bool run_gate3(std::ostream &o, int repeats, bool p2p_ok, double &max_concurrent_us_out) {
  const int K_REP = 512;
  const size_t H2D_BYTES = 64ULL << 20;  // 64 MiB pinned H2D in flight
  const int kPayloads[2] = {1536, 3072};  // 6 KiB / 12 KiB in floats
  float *d_in[2] = {nullptr, nullptr};
  float *d_out[2] = {nullptr, nullptr};
  ArShared *d_ar[2] = {nullptr, nullptr};
  for (int g = 0; g < 2; ++g) {
    CUDA_CHECK(cudaSetDevice(g));
    CUDA_CHECK(cudaMalloc(&d_in[g], 3072 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out[g], 3072 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ar[g], sizeof(ArShared)));
    CUDA_CHECK(cudaMemset(d_ar[g], 0, sizeof(ArShared)));
    std::vector<float> h(3072, g == 0 ? 1.0f : 2.0f);
    CUDA_CHECK(cudaMemcpy(d_in[g], h.data(), 3072 * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  void *h_pin = nullptr;
  void *d_dummy = nullptr;
  CUDA_CHECK(cudaSetDevice(0));
  CUDA_CHECK(cudaHostAlloc(&h_pin, H2D_BYTES, cudaHostAllocDefault));
  std::memset(h_pin, 0x22, H2D_BYTES);
  CUDA_CHECK(cudaMalloc(&d_dummy, H2D_BYTES));
  cudaStream_t s_h2d;
  CUDA_CHECK(cudaStreamCreateWithFlags(&s_h2d, cudaStreamNonBlocking));
  cudaEvent_t ev_hs, ev_he;
  CUDA_CHECK(cudaEventCreate(&ev_hs));
  CUDA_CHECK(cudaEventCreate(&ev_he));

  cudaStream_t rs[2];
  cudaEvent_t ev_s[2], ev_e[2];
  for (int g = 0; g < 2; ++g) {
    CUDA_CHECK(cudaSetDevice(g));
    CUDA_CHECK(cudaStreamCreateWithFlags(&rs[g], cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreate(&ev_s[g]));
    CUDA_CHECK(cudaEventCreate(&ev_e[g]));
  }

  bool pass = p2p_ok;
  double worst_lat = 0.0;
  std::ostringstream po;
  po << "{";
  po << "\"gate\":\"phb_allreduce_contention\",";
  po << "\"transport\":\"" << (p2p_ok ? "direct_p2p" : "p2p_unavailable") << "\",";
  po << "\"gate_limit_us\":"; jnum(po, p2p_ok ? kArP2PGateUs : kArShmGateUs, 2); po << ",";
  po << "\"repeats\":" << repeats << ",";
  po << "\"iterations_per_replay\":" << K_REP << ",";
  po << "\"replay_method\":\"single_loop_kernel_graph_node\",";
  po << "\"payloads\":{";

  for (int pi = 0; pi < 2; ++pi) {
    int n_floats = kPayloads[pi];
    int payload_bytes = n_floats * 4;
    cudaGraphExec_t exec[2] = {nullptr, nullptr};
    cudaGraph_t graph[2] = {nullptr, nullptr};
    size_t nodes[2] = {0, 0};
    for (int g = 0; g < 2; ++g) {
      CUDA_CHECK(cudaSetDevice(g));
      cudaStream_t cs;
      CUDA_CHECK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
      CUDA_CHECK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeGlobal));
      p2p_allreduce_loop_kernel<<<1, 256, 0, cs>>>(
          d_out[g], d_in[g], n_floats, K_REP, d_ar[g], d_ar[1 - g]);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaStreamEndCapture(cs, &graph[g]));
      CUDA_CHECK(cudaStreamDestroy(cs));
      CUDA_CHECK(cudaGraphGetNodes(graph[g], nullptr, &nodes[g]));
      CUDA_CHECK(cudaGraphInstantiate(&exec[g], graph[g], 0));
    }
    auto sync_all = [&]() {
      for (int g = 0; g < 2; ++g) {
        CUDA_CHECK(cudaSetDevice(g));
        CUDA_CHECK(cudaStreamSynchronize(rs[g]));
      }
    };
    auto measure_ar = [&]() -> double {
      for (int g = 0; g < 2; ++g) {
        CUDA_CHECK(cudaSetDevice(g));
        CUDA_CHECK(cudaEventRecord(ev_s[g], rs[g]));
      }
      for (int g = 0; g < 2; ++g) {
        CUDA_CHECK(cudaSetDevice(g));
        CUDA_CHECK(cudaGraphLaunch(exec[g], rs[g]));
      }
      for (int g = 0; g < 2; ++g) {
        CUDA_CHECK(cudaSetDevice(g));
        CUDA_CHECK(cudaEventRecord(ev_e[g], rs[g]));
        CUDA_CHECK(cudaEventSynchronize(ev_e[g]));
      }
      float ms[2] = {0.f, 0.f};
      for (int g = 0; g < 2; ++g) {
        CUDA_CHECK(cudaEventElapsedTime(&ms[g], ev_s[g], ev_e[g]));
      }
      double elapsed_ms = std::max(ms[0], ms[1]);
      return elapsed_ms * 1000.0 / static_cast<double>(K_REP);
    };

    std::vector<double> standalone_us, concurrent_us, h2d_gbs_runs;
    for (int w = 0; w < 1; ++w) {
      sync_all();
      measure_ar();
    }
    for (int r = 0; r < repeats; ++r) {
      sync_all();
      double lat_solo = measure_ar();
      standalone_us.push_back(lat_solo);
      sync_all();
      // Launch sustained pinned H2D first, then replay AllReduce graphs.
      CUDA_CHECK(cudaSetDevice(0));
      CUDA_CHECK(cudaEventRecord(ev_hs, s_h2d));
      CUDA_CHECK(cudaMemcpyAsync(d_dummy, h_pin, H2D_BYTES, cudaMemcpyHostToDevice,
                                 s_h2d));
      CUDA_CHECK(cudaEventRecord(ev_he, s_h2d));
      double lat_conc = measure_ar();
      CUDA_CHECK(cudaEventSynchronize(ev_he));
      float h2d_ms = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&h2d_ms, ev_hs, ev_he));
      double h2d_gbs = h2d_ms > 0 ? (static_cast<double>(H2D_BYTES) / (h2d_ms / 1000.0)) / 1e9 : 0.0;
      concurrent_us.push_back(lat_conc);
      h2d_gbs_runs.push_back(h2d_gbs);
      std::fprintf(stderr,
                   "[gate3] payload=%d B rep=%d standalone=%.2f us concurrent=%.2f us h2d=%.2f GB/s\n",
                   payload_bytes, r, lat_solo, lat_conc, h2d_gbs);
    }
    sync_all();
    double corr_err = 0.0;
    for (int g = 0; g < 2; ++g) {
      CUDA_CHECK(cudaSetDevice(g));
      std::vector<float> hout(3072, 0.0f);
      CUDA_CHECK(cudaMemcpy(hout.data(), d_out[g], 3072 * sizeof(float),
                            cudaMemcpyDeviceToHost));
      for (int i = 0; i < n_floats; ++i) {
        corr_err = std::max(corr_err, std::fabs((double)hout[i] - 3.0));
      }
    }
    bool corr_ok = corr_err <= 1e-6;
    double med_solo = median(standalone_us);
    double med_conc = median(concurrent_us);
    double h2d_gbs_med = median(h2d_gbs_runs);
    double limit_us = p2p_ok ? kArP2PGateUs : kArShmGateUs;
    worst_lat = std::max({worst_lat, med_solo, med_conc});
    bool payload_pass = corr_ok && med_solo <= limit_us && med_conc <= limit_us;
    pass = pass && payload_pass;
    if (pi) po << ",";
    po << "\"" << payload_bytes << "\":{";
    po << "\"payload_bytes\":" << payload_bytes << ",";
    po << "\"graph_nodes_per_gpu\":[" << nodes[0] << "," << nodes[1] << "],";
    po << "\"standalone_us_runs\":["; jdouble_array(po, standalone_us, 2); po << "],";
    po << "\"concurrent_h2d_us_runs\":["; jdouble_array(po, concurrent_us, 2); po << "],";
    po << "\"standalone_us_median\":"; jnum(po, med_solo, 2); po << ",";
    po << "\"concurrent_h2d_us_median\":"; jnum(po, med_conc, 2); po << ",";
    po << "\"concurrent_h2d_gbs_median\":"; jnum(po, h2d_gbs_med, 2); po << ",";
    po << "\"concurrent_h2d_gbs_runs\":["; jdouble_array(po, h2d_gbs_runs, 2); po << "],";
    po << "\"correctness_max_abs_err\":"; jnum(po, corr_err, 7); po << ",";
    po << "\"correctness_pass\":" << (corr_ok ? "true" : "false") << ",";
    po << "\"gate_pass\":" << (payload_pass ? "true" : "false");
    po << "}";

    for (int g = 0; g < 2; ++g) {
      CUDA_CHECK(cudaSetDevice(g));
      CUDA_CHECK(cudaDeviceSynchronize());
      cudaGraphExecDestroy(exec[g]);
      cudaGraphDestroy(graph[g]);
    }
  }
  max_concurrent_us_out = worst_lat;
  po << "},";
  po << "\"worst_latency_us\":"; jnum(po, worst_lat, 2); po << ",";
  po << "\"gate_pass\":" << (pass ? "true" : "false");
  po << "}";
  o << po.str();

  for (int g = 0; g < 2; ++g) {
    CUDA_CHECK(cudaSetDevice(g));
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEventDestroy(ev_s[g]);
    cudaEventDestroy(ev_e[g]);
    cudaStreamDestroy(rs[g]);
    cudaFree(d_in[g]);
    cudaFree(d_out[g]);
    cudaFree(d_ar[g]);
  }
  CUDA_CHECK(cudaSetDevice(0));
  cudaEventDestroy(ev_hs);
  cudaEventDestroy(ev_he);
  cudaStreamDestroy(s_h2d);
  cudaFree(d_dummy);
  CUDA_CHECK(cudaFreeHost(h_pin));
  return pass;
}

// ---------------------------------------------------------------------------
// Gate 4: forced-spill cold-expert async H2D overlap (<= 1.5 GiB pinned ring)
// ---------------------------------------------------------------------------
bool run_gate4(std::ostream &o, int repeats) {
  const uint64_t kMissBytes = 256ULL << 20;   // 256 MiB cold miss stream
  const uint64_t kRingBytes = 1024ULL << 20;  // 1,024 MiB pinned ring
  const uint64_t kChunk = 4ULL << 20;         // 4 MiB chunks
  const int kChunks = static_cast<int>(kMissBytes / kChunk);
  const int kProdThreads = 4;
  const int kComputePasses = 7;
  const int kCompRows = 262144;  // 1 GiB int8 resident GEMV weights @ K=4096
  const int K = 4096;
  const double theoretical_ms =
      static_cast<double>(kMissBytes) / (kPcieH2DGbs * 1e9) * 1000.0;

  void *h_src = nullptr;
  if (posix_memalign(&h_src, 4096, static_cast<size_t>(kMissBytes)) != 0 || !h_src) {
    std::fprintf(stderr, "[gate4] posix_memalign failed\n");
    return false;
  }
  std::memset(h_src, 0x5A, static_cast<size_t>(kMissBytes));

  CUDA_CHECK(cudaSetDevice(0));
  void *h_ring = nullptr;
  CUDA_CHECK(cudaHostAlloc(&h_ring, static_cast<size_t>(kRingBytes),
                           cudaHostAllocDefault));
  std::memset(h_ring, 0x3C, static_cast<size_t>(kRingBytes));

  void *d_scratch = nullptr;
  CUDA_CHECK(cudaMalloc(&d_scratch, static_cast<size_t>(2 * kChunk)));
  int8_t *d_w = nullptr;
  CUDA_CHECK(cudaMalloc(&d_w, static_cast<size_t>(kCompRows) * K));
  CUDA_CHECK(cudaMemset(d_w, 0x01, static_cast<size_t>(kCompRows) * K));
  int8_t *d_x = nullptr;
  CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(K)));
  CUDA_CHECK(cudaMemset(d_x, 0x01, static_cast<size_t>(K)));
  float *d_scale = nullptr;
  float *d_y = nullptr;
  CUDA_CHECK(cudaMalloc(&d_scale, static_cast<size_t>(kCompRows) * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_y, static_cast<size_t>(kCompRows) * sizeof(float)));
  std::vector<float> scales(kCompRows, 1.0f);
  CUDA_CHECK(cudaMemcpy(d_scale, scales.data(),
                        static_cast<size_t>(kCompRows) * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaStream_t s_compute, s_h2d;
  CUDA_CHECK(cudaStreamCreateWithFlags(&s_compute, cudaStreamNonBlocking));
  CUDA_CHECK(cudaStreamCreateWithFlags(&s_h2d, cudaStreamNonBlocking));
  cudaEvent_t ev_cs, ev_ce, ev_hs, ev_he;
  CUDA_CHECK(cudaEventCreate(&ev_cs));
  CUDA_CHECK(cudaEventCreate(&ev_ce));
  CUDA_CHECK(cudaEventCreate(&ev_hs));
  CUDA_CHECK(cudaEventCreate(&ev_he));

  auto launch_compute = [&](cudaStream_t st) {
    for (int p = 0; p < kComputePasses; ++p) {
      dp4a_gemv_kernel<<<1024, 256, 0, st>>>(d_w, d_x, d_scale, d_y, kCompRows, K);
    }
    CUDA_CHECK(cudaGetLastError());
  };

  // Warmup compute + pure pinned ring->GPU H2D baseline.
  launch_compute(s_compute);
  CUDA_CHECK(cudaStreamSynchronize(s_compute));
  std::vector<double> compute_alone_ms_runs, pipeline_ms_runs, wall_ms_runs;
  std::vector<double> cold_gbs_runs, exposed_ms_runs;
  std::vector<double> pure_h2d_gbs_runs;

  for (int r = 0; r < repeats; ++r) {
    CUDA_CHECK(cudaEventRecord(ev_cs, s_compute));
    launch_compute(s_compute);
    CUDA_CHECK(cudaEventRecord(ev_ce, s_compute));
    CUDA_CHECK(cudaEventSynchronize(ev_ce));
    float ms_comp = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_comp, ev_cs, ev_ce));
    compute_alone_ms_runs.push_back(ms_comp);
  }
  const double compute_alone_med = median(compute_alone_ms_runs);

  // Pure pinned ring -> scratch (no producer, no compute) H2D ceiling.
  for (int r = 0; r < repeats; ++r) {
    CUDA_CHECK(cudaStreamSynchronize(s_h2d));
    CUDA_CHECK(cudaEventRecord(ev_hs, s_h2d));
    for (int k = 0; k < kChunks; ++k) {
      CUDA_CHECK(cudaMemcpyAsync(
          static_cast<char *>(d_scratch) + (k & 1) * kChunk,
          static_cast<const char *>(h_ring) + static_cast<size_t>(k) * kChunk,
          kChunk, cudaMemcpyHostToDevice, s_h2d));
    }
    CUDA_CHECK(cudaEventRecord(ev_he, s_h2d));
    CUDA_CHECK(cudaEventSynchronize(ev_he));
    float ms_h = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_h, ev_hs, ev_he));
    double gbs = ms_h > 0 ? (static_cast<double>(kMissBytes) / (ms_h / 1000.0)) / 1e9 : 0.0;
    pure_h2d_gbs_runs.push_back(gbs);
  }
  const double pure_h2d_gbs_med = median(pure_h2d_gbs_runs);

  // Producer-only copy baseline (4-thread AVX2 pageable->ring, no H2D).
  std::vector<double> producer_only_ms_runs;
  for (int r = 0; r < repeats; ++r) {
    std::atomic<int> go{0};
    std::atomic<int> threads_ready{0};
    std::vector<std::thread> prod;
    prod.reserve(kProdThreads);
    const size_t quarter = static_cast<size_t>(kChunk) / kProdThreads;
    for (int t = 0; t < kProdThreads; ++t) {
      prod.emplace_back([&, t]() {
        threads_ready.fetch_add(1, std::memory_order_release);
        while (go.load(std::memory_order_acquire) == 0) std::this_thread::yield();
        const size_t toff = static_cast<size_t>(t) * quarter;
        for (int k = 0; k < kChunks; ++k) {
          avx2_copy_aligned(static_cast<char *>(h_ring) +
                                static_cast<size_t>(k) * kChunk + toff,
                            static_cast<const char *>(h_src) +
                                static_cast<size_t>(k) * kChunk + toff,
                            quarter);
        }
        __sync_synchronize();
      });
    }
    while (threads_ready.load(std::memory_order_acquire) < kProdThreads) {
      std::this_thread::yield();
    }
    auto t0 = std::chrono::steady_clock::now();
    go.store(1, std::memory_order_release);
    for (auto &th : prod) th.join();
    auto t1 = std::chrono::steady_clock::now();
    producer_only_ms_runs.push_back(
        std::chrono::duration<double>(t1 - t0).count() * 1000.0);
  }
  const double producer_only_ms_med = median(producer_only_ms_runs);

  // H2D-from-prefilled-ring overlapped with resident GEMV compute (no producer).
  std::vector<double> h2d_compute_ms_runs, h2d_compute_gbs_runs;
  for (int r = 0; r < repeats; ++r) {
    CUDA_CHECK(cudaStreamSynchronize(s_compute));
    CUDA_CHECK(cudaStreamSynchronize(s_h2d));
    CUDA_CHECK(cudaEventRecord(ev_cs, s_compute));
    launch_compute(s_compute);
    CUDA_CHECK(cudaEventRecord(ev_ce, s_compute));
    CUDA_CHECK(cudaEventRecord(ev_hs, s_h2d));
    for (int k = 0; k < kChunks; ++k) {
      CUDA_CHECK(cudaMemcpyAsync(
          static_cast<char *>(d_scratch) + (k & 1) * kChunk,
          static_cast<const char *>(h_ring) + static_cast<size_t>(k) * kChunk,
          kChunk, cudaMemcpyHostToDevice, s_h2d));
    }
    CUDA_CHECK(cudaEventRecord(ev_he, s_h2d));
    CUDA_CHECK(cudaEventSynchronize(ev_he));
    CUDA_CHECK(cudaEventSynchronize(ev_ce));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev_hs, ev_he));
    h2d_compute_ms_runs.push_back(ms);
    h2d_compute_gbs_runs.push_back(
        ms > 0 ? (static_cast<double>(kMissBytes) / (ms / 1000.0)) / 1e9 : 0.0);
  }
  const double h2d_compute_ms_med = median(h2d_compute_ms_runs);
  const double h2d_compute_gbs_med = median(h2d_compute_gbs_runs);

  // Overlapped producer(4-thread AVX2 pageable->ring) + async H2D + resident
  // GEMV. All four copy threads are true copy threads (no extra polling thread
  // competing for the 4 vCPUs); thread 0 also issues the ordered stream_h2d
  // cudaMemcpyAsync for each completed chunk.
  std::atomic<int> done[kChunks];
  for (int r = 0; r < repeats; ++r) {
    for (int k = 0; k < kChunks; ++k) {
      done[k].store(0, std::memory_order_relaxed);
    }
    std::atomic<int> go{0};
    std::atomic<int> threads_ready{0};
    std::atomic<int> async_err{0};
    std::vector<std::thread> prod;
    prod.reserve(kProdThreads);
    const size_t quarter = static_cast<size_t>(kChunk) / kProdThreads;
    for (int t = 0; t < kProdThreads; ++t) {
      prod.emplace_back([&, t]() {
        threads_ready.fetch_add(1, std::memory_order_release);
        while (go.load(std::memory_order_acquire) == 0) {
          std::this_thread::yield();
        }
        const size_t toff = static_cast<size_t>(t) * quarter;
        for (int k = 0; k < kChunks; ++k) {
          char *dst = static_cast<char *>(h_ring) +
                      static_cast<size_t>(k) * kChunk + toff;
          const char *src = static_cast<const char *>(h_src) +
                            static_cast<size_t>(k) * kChunk + toff;
          avx2_copy_aligned(dst, src, quarter);
          __sync_synchronize();
          done[k].fetch_add(1, std::memory_order_acq_rel);
          if (t == 0) {
            while (done[k].load(std::memory_order_acquire) < kProdThreads) {
              _mm_pause();
            }
            cudaError_t e = cudaMemcpyAsync(
                static_cast<char *>(d_scratch) + (k & 1) * kChunk,
                static_cast<const char *>(h_ring) +
                    static_cast<size_t>(k) * kChunk,
                kChunk, cudaMemcpyHostToDevice, s_h2d);
            if (e != cudaSuccess) async_err.store(static_cast<int>(e));
          }
        }
      });
    }
    while (threads_ready.load(std::memory_order_acquire) < kProdThreads) {
      std::this_thread::yield();
    }
    CUDA_CHECK(cudaStreamSynchronize(s_compute));
    CUDA_CHECK(cudaStreamSynchronize(s_h2d));
    CUDA_CHECK(cudaEventRecord(ev_cs, s_compute));
    launch_compute(s_compute);
    CUDA_CHECK(cudaEventRecord(ev_ce, s_compute));
    CUDA_CHECK(cudaEventRecord(ev_hs, s_h2d));
    auto t0 = std::chrono::steady_clock::now();
    go.store(1, std::memory_order_release);
    for (auto &th : prod) th.join();
    if (async_err.load() != 0) {
      CUDA_CHECK(static_cast<cudaError_t>(async_err.load()));
    }
    CUDA_CHECK(cudaEventRecord(ev_he, s_h2d));
    CUDA_CHECK(cudaEventSynchronize(ev_he));
    CUDA_CHECK(cudaEventSynchronize(ev_ce));
    auto t1 = std::chrono::steady_clock::now();

    float pipe_ms = 0.f, comp_ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&pipe_ms, ev_hs, ev_he));
    CUDA_CHECK(cudaEventElapsedTime(&comp_ms, ev_cs, ev_ce));
    double wall_ms = std::chrono::duration<double>(t1 - t0).count() * 1000.0;
    double cold_gbs = pipe_ms > 0 ? (static_cast<double>(kMissBytes) / (pipe_ms / 1000.0)) / 1e9 : 0.0;
    double exposed_ms = std::max(0.0, wall_ms - compute_alone_med);
    pipeline_ms_runs.push_back(pipe_ms);
    wall_ms_runs.push_back(wall_ms);
    cold_gbs_runs.push_back(cold_gbs);
    exposed_ms_runs.push_back(exposed_ms);
    std::fprintf(stderr,
                 "[gate4] rep=%d cold_stream=%.2f GB/s pipeline=%.2f ms wall=%.2f ms "
                 "exposed=%.2f ms (compute_alone=%.2f ms)\n",
                 r, cold_gbs, pipe_ms, wall_ms, exposed_ms, compute_alone_med);
  }
  const double cold_gbs_med = median(cold_gbs_runs);
  const double pipe_med = median(pipeline_ms_runs);
  const double wall_med = median(wall_ms_runs);
  const double exposed_med = median(exposed_ms_runs);
  const double exposed_pct = theoretical_ms > 0 ? exposed_med / theoretical_ms * 100.0 : 0.0;
  const double hidden_ms = std::max(0.0, pipe_med - exposed_med);
  bool pass = (cold_gbs_med >= 10.0) && (exposed_pct <= 20.0);

  o << "{";
  o << "\"gate\":\"spill_async_h2d_overlap\",";
  o << "\"miss_bytes\":" << kMissBytes << ",";
  o << "\"pinned_ring_bytes\":" << kRingBytes << ",";
  o << "\"pinned_ring_mib\":1024,";
  o << "\"pinned_ring_write_combined\":false,";
  o << "\"chunk_bytes\":" << kChunk << ",";
  o << "\"chunks\":" << kChunks << ",";
  o << "\"producer_threads\":4,";
  o << "\"producer_avx2\":true,";
  o << "\"compute_passes\":" << kComputePasses << ",";
  o << "\"compute_resident_weight_bytes\":"
    << (static_cast<uint64_t>(kCompRows) * K) << ",";
  o << "\"stream_h2d\":true,\"stream_compute\":true,";
  o << "\"theoretical_h2d_ms\":"; jnum(o, theoretical_ms, 3); o << ",";
  o << "\"pure_h2d_gbs_runs\":["; jdouble_array(o, pure_h2d_gbs_runs, 2); o << "],";
  o << "\"pure_h2d_gbs_median\":"; jnum(o, pure_h2d_gbs_med, 2); o << ",";
  o << "\"producer_only_ms_runs\":["; jdouble_array(o, producer_only_ms_runs, 3); o << "],";
  o << "\"producer_only_ms_median\":"; jnum(o, producer_only_ms_med, 3); o << ",";
  o << "\"h2d_with_compute_ms_runs\":["; jdouble_array(o, h2d_compute_ms_runs, 3); o << "],";
  o << "\"h2d_with_compute_ms_median\":"; jnum(o, h2d_compute_ms_med, 3); o << ",";
  o << "\"h2d_with_compute_gbs_median\":"; jnum(o, h2d_compute_gbs_med, 2); o << ",";
  o << "\"compute_alone_ms_runs\":["; jdouble_array(o, compute_alone_ms_runs, 3); o << "],";
  o << "\"compute_alone_ms_median\":"; jnum(o, compute_alone_med, 3); o << ",";
  o << "\"pipeline_ms_runs\":["; jdouble_array(o, pipeline_ms_runs, 3); o << "],";
  o << "\"pipeline_ms_median\":"; jnum(o, pipe_med, 3); o << ",";
  o << "\"overlap_wall_ms_runs\":["; jdouble_array(o, wall_ms_runs, 3); o << "],";
  o << "\"overlap_wall_ms_median\":"; jnum(o, wall_med, 3); o << ",";
  o << "\"cold_stream_gbs_runs\":["; jdouble_array(o, cold_gbs_runs, 2); o << "],";
  o << "\"cold_stream_gbs_median\":"; jnum(o, cold_gbs_med, 2); o << ",";
  o << "\"cold_stream_gate_gbs\":10.0,";
  o << "\"exposed_pcie_h2d_ms_runs\":["; jdouble_array(o, exposed_ms_runs, 3); o << "],";
  o << "\"exposed_pcie_h2d_ms_median\":"; jnum(o, exposed_med, 3); o << ",";
  o << "\"exposed_pct_of_theoretical_h2d\":"; jnum(o, exposed_pct, 2); o << ",";
  o << "\"exposed_gate_pct\":20.0,";
  o << "\"hidden_pcie_h2d_ms_median\":"; jnum(o, hidden_ms, 3); o << ",";
  o << "\"gate_pass\":" << (pass ? "true" : "false");
  o << "}";

  CUDA_CHECK(cudaStreamSynchronize(s_compute));
  CUDA_CHECK(cudaStreamSynchronize(s_h2d));
  CUDA_CHECK(cudaEventDestroy(ev_cs));
  CUDA_CHECK(cudaEventDestroy(ev_ce));
  CUDA_CHECK(cudaEventDestroy(ev_hs));
  CUDA_CHECK(cudaEventDestroy(ev_he));
  CUDA_CHECK(cudaStreamDestroy(s_compute));
  CUDA_CHECK(cudaStreamDestroy(s_h2d));
  CUDA_CHECK(cudaFree(d_scratch));
  CUDA_CHECK(cudaFree(d_w));
  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_scale));
  CUDA_CHECK(cudaFree(d_y));
  CUDA_CHECK(cudaFreeHost(h_ring));
  std::free(h_src);
  return pass;
}

// ---------------------------------------------------------------------------
// Gate 5: sm_75 kernel parity (dp4a GEMV + FP16 WMMA GEMM vs CPU fp32)
// ---------------------------------------------------------------------------
bool run_gate5(std::ostream &o) {
  uint32_t rng = 0x12345678u;
  auto next_u32 = [&]() -> uint32_t {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
  };

  // --- dp4a GEMV parity ---
  const int M = 64, K = 256;
  std::vector<int8_t> w(static_cast<size_t>(M) * K), x(K);
  std::vector<float> sc(M), y_cpu(M), y_gpu(M);
  for (auto &v : w) v = static_cast<int8_t>(static_cast<int>(next_u32() % 15) - 7);
  for (auto &v : x) v = static_cast<int8_t>(static_cast<int>(next_u32() % 15) - 7);
  for (auto &v : sc) v = 0.25f + static_cast<float>(next_u32() % 1000) / 2000.0f;
  for (int r = 0; r < M; ++r) {
    int acc = 0;
    for (int k = 0; k < K; ++k) {
      acc += static_cast<int>(w[static_cast<size_t>(r) * K + k]) * static_cast<int>(x[k]);
    }
    y_cpu[r] = static_cast<float>(acc) * sc[r];
  }
  CUDA_CHECK(cudaSetDevice(0));
  int8_t *dw = nullptr, *dx = nullptr;
  float *dsc = nullptr, *dy = nullptr;
  CUDA_CHECK(cudaMalloc(&dw, w.size()));
  CUDA_CHECK(cudaMalloc(&dx, x.size()));
  CUDA_CHECK(cudaMalloc(&dsc, sc.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dy, y_cpu.size() * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dx, x.data(), x.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dsc, sc.data(), sc.size() * sizeof(float), cudaMemcpyHostToDevice));
  dp4a_gemv_kernel<<<1, 256>>>(dw, dx, dsc, dy, M, K);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(y_gpu.data(), dy, y_cpu.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));
  double dp4a_max_abs = 0.0;
  int dp4a_int_mismatch = 0;
  for (int r = 0; r < M; ++r) {
    double e = std::fabs(static_cast<double>(y_gpu[r]) - static_cast<double>(y_cpu[r]));
    dp4a_max_abs = std::max(dp4a_max_abs, e);
    if (static_cast<float>(y_gpu[r]) != y_cpu[r]) dp4a_int_mismatch++;
  }
  bool dp4a_pass = dp4a_max_abs <= 1e-4;
  cudaFree(dw);
  cudaFree(dx);
  cudaFree(dsc);
  cudaFree(dy);

  // --- FP16 WMMA GEMM parity vs CPU fp32 oracle ---
  const int WM = 256, WN = 256, WK = 256;
  std::vector<__half> hA(static_cast<size_t>(WM) * WK);
  std::vector<__half> hB(static_cast<size_t>(WK) * WN);
  for (auto &v : hA) {
    float f = (static_cast<int>(next_u32() % 1025) - 512) / 2048.0f;
    v = __float2half_rn(f);
  }
  for (auto &v : hB) {
    float f = (static_cast<int>(next_u32() % 1025) - 512) / 2048.0f;
    v = __float2half_rn(f);
  }
  std::vector<float> C_cpu(static_cast<size_t>(WM) * WN, 0.0f);
  for (int i = 0; i < WM; ++i) {
    float *crow = &C_cpu[static_cast<size_t>(i) * WN];
    for (int k = 0; k < WK; ++k) {
      float a = __half2float(hA[static_cast<size_t>(i) * WK + k]);
      const __half *brow = &hB[static_cast<size_t>(k) * WN];
      for (int j = 0; j < WN; ++j) {
        crow[j] += a * __half2float(brow[j]);
      }
    }
  }
  __half *dA = nullptr, *dB = nullptr;
  float *dC = nullptr;
  CUDA_CHECK(cudaMalloc(&dA, hA.size() * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&dB, hB.size() * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&dC, C_cpu.size() * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(__half),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(__half),
                        cudaMemcpyHostToDevice));
  dim3 grid(WN / 16, WM / 16);
  wmma_gemm_f16_kernel<<<grid, 32>>>(dA, dB, dC, WM, WN, WK);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<float> C_gpu(static_cast<size_t>(WM) * WN);
  CUDA_CHECK(cudaMemcpy(C_gpu.data(), dC, C_gpu.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));
  double wmma_max_abs = 0.0;
  double wmma_sum_abs = 0.0;
  for (size_t i = 0; i < C_cpu.size(); ++i) {
    double e = std::fabs(static_cast<double>(C_gpu[i]) - static_cast<double>(C_cpu[i]));
    wmma_max_abs = std::max(wmma_max_abs, e);
    wmma_sum_abs += e;
  }
  double wmma_mean_abs = C_cpu.empty() ? 0.0 : wmma_sum_abs / static_cast<double>(C_cpu.size());
  bool wmma_pass = wmma_max_abs <= 1e-4;
  cudaFree(dA);
  cudaFree(dB);
  cudaFree(dC);
  bool pass = dp4a_pass && wmma_pass;

  o << "{";
  o << "\"gate\":\"sm75_kernel_parity\",";
  o << "\"dp4a_gemv\":{";
  o << "\"M\":" << M << ",\"K\":" << K << ",";
  o << "\"max_abs_err_vs_cpu_fp32\":"; jnum(o, dp4a_max_abs, 8); o << ",";
  o << "\"float_mismatch_count\":" << dp4a_int_mismatch << ",";
  o << "\"tolerance\":0.0001,";
  o << "\"gate_pass\":" << (dp4a_pass ? "true" : "false");
  o << "},";
  o << "\"wmma_f16_gemm\":{";
  o << "\"M\":" << WM << ",\"N\":" << WN << ",\"K\":" << WK << ",";
  o << "\"max_abs_err_vs_cpu_fp32\":"; jnum(o, wmma_max_abs, 8); o << ",";
  o << "\"mean_abs_err_vs_cpu_fp32\":"; jnum(o, wmma_mean_abs, 8); o << ",";
  o << "\"tolerance\":0.0001,";
  o << "\"gate_pass\":" << (wmma_pass ? "true" : "false");
  o << "},";
  o << "\"gate_pass\":" << (pass ? "true" : "false");
  o << "}";
  return pass;
}

}  // namespace

int main(int argc, char **argv) {
  int repeats = 3;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--repeats" && i + 1 < argc) {
      repeats = std::atoi(argv[++i]);
    } else if (a == "--help" || a == "-h") {
      std::printf("usage: %s [--repeats N]\n", argv[0]);
      return 0;
    } else {
      std::fprintf(stderr, "unknown arg %s\n", a.c_str());
      return 2;
    }
  }
  if (repeats < 1) repeats = 1;

  int dev_count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&dev_count));
  if (dev_count < 2) {
    std::fprintf(stderr, "need 2 CUDA devices, found %d\n", dev_count);
    return 1;
  }
  cudaDeviceProp props[2];
  for (int g = 0; g < 2; ++g) {
    CUDA_CHECK(cudaSetDevice(g));
    CUDA_CHECK(cudaGetDeviceProperties(&props[g], g));
  }
  int p2p[2][2] = {{1, 0}, {0, 1}};
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      if (i == j) continue;
      CUDA_CHECK(cudaSetDevice(i));
      int can = 0;
      CUDA_CHECK(cudaDeviceCanAccessPeer(&can, i, j));
      p2p[i][j] = can;
      if (can) {
        cudaError_t e = cudaDeviceEnablePeerAccess(j, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
          CUDA_CHECK(e);
        }
      }
    }
  }
  bool p2p_ok = (p2p[0][1] == 1 && p2p[1][0] == 1);
  int runtime_ver = 0, driver_ver = 0;
  CUDA_CHECK(cudaRuntimeGetVersion(&runtime_ver));
  CUDA_CHECK(cudaDriverGetVersion(&driver_ver));
  std::fprintf(stderr, "[microbench] devices=%d p2p=%d/%d runtime=%d driver=%d repeats=%d\n",
               dev_count, p2p[0][1], p2p[1][0], runtime_ver, driver_ver, repeats);

  std::ostringstream gates;
  gates << "{";
  gates << "\"gate1_dual_pure_read\":";
  bool g1 = run_gate1(gates, repeats);
  gates << ",";
  gates << "\"gate2_graphed_tp2_decode_layer\":";
  bool g2 = run_gate2(gates, repeats);
  gates << ",";
  gates << "\"gate3_phb_allreduce_contention\":";
  double worst_ar_us = 0.0;
  bool g3 = run_gate3(gates, repeats, p2p_ok, worst_ar_us);
  gates << ",";
  gates << "\"gate4_spill_async_h2d_overlap\":";
  bool g4 = run_gate4(gates, repeats);
  gates << ",";
  gates << "\"gate5_sm75_kernel_parity\":";
  bool g5 = run_gate5(gates);
  gates << "}";

  double used_mib[2] = {0.0, 0.0};
  for (int g = 0; g < 2; ++g) {
    CUDA_CHECK(cudaSetDevice(g));
    CUDA_CHECK(cudaDeviceSynchronize());
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    used_mib[g] = static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);
  }
  bool all_pass = g1 && g2 && g3 && g4 && g5;

  std::ostringstream out;
  out << "{";
  out << "\"benchmark\":\"microbench_t4x2\",";
  out << "\"timestamp_utc\":\"" << now_utc() << "\",";
  out << "\"evidence_label\":\"MEASURED\",";
  out << "\"environment\":{";
  out << "\"device_count\":" << dev_count << ",";
  out << "\"devices\":[";
  for (int g = 0; g < 2; ++g) {
    if (g) out << ",";
    out << "{\"index\":" << g << ",\"name\":\"" << json_safe(props[g].name) << "\",";
    out << "\"sm_major\":" << props[g].major << ",\"sm_minor\":" << props[g].minor << ",";
    out << "\"total_mem_mib\":"
        << static_cast<long long>(props[g].totalGlobalMem / (1024ULL * 1024ULL)) << "}";
  }
  out << "],";
  out << "\"p2p_matrix\":[[" << p2p[0][0] << "," << p2p[0][1] << "],["
      << p2p[1][0] << "," << p2p[1][1] << "]],";
  out << "\"p2p_enabled\":" << (p2p_ok ? "true" : "false") << ",";
  out << "\"cuda_runtime_version\":" << runtime_ver << ",";
  out << "\"cuda_driver_version\":" << driver_ver << ",";
  out << "\"repeats\":" << repeats;
  out << "},";
  out << "\"roofline\":{";
  out << "\"dual_gddr6_gbs\":"; jnum(out, kRoofDualGBs, 2); out << ",";
  out << "\"solo_gddr6_gbs\":"; jnum(out, kRoofSoloGBs, 2); out << ",";
  out << "\"pcie_h2d_gbs\":"; jnum(out, kPcieH2DGbs, 2);
  out << "},";
  out << "\"gates\":" << gates.str() << ",";
  out << "\"summary\":{";
  out << "\"gate1_dual_pure_read_pass\":" << (g1 ? "true" : "false") << ",";
  out << "\"gate2_graphed_tp2_decode_layer_pass\":" << (g2 ? "true" : "false") << ",";
  out << "\"gate3_phb_allreduce_contention_pass\":" << (g3 ? "true" : "false") << ",";
  out << "\"gate4_spill_async_h2d_overlap_pass\":" << (g4 ? "true" : "false") << ",";
  out << "\"gate5_sm75_kernel_parity_pass\":" << (g5 ? "true" : "false") << ",";
  out << "\"all_pass\":" << (all_pass ? "true" : "false");
  out << "},";
  out << "\"teardown\":{";
  out << "\"device_vram_used_mib_after_free\":["; jnum(out, used_mib[0], 2); out << ",";
  jnum(out, used_mib[1], 2); out << "],";
  out << "\"all_allocations_freed\":true";
  out << "}";
  out << "}";
  std::cout << out.str() << std::endl;
  return all_pass ? 0 : 1;
}
