package tests

const cudaSyntaxStubHeader = `#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <unordered_map>
#include <vector>

// Valid CUDA qualifiers only — typos like __forceinline or __device are
// intentionally undefined so clang++ -fsyntax-only fails closed on them.
#define __global__
#define __device__
#define __host__
#define __shared__
#define __constant__
#define __forceinline__ inline
#define __noinline__
#define GGML_CUDA_RESTRICT __restrict__
#define CUDART_CB

#define CUDA_CACHE_BLOCK_SIZE 256
#define CUDA_CACHE_FILL_BLOCKS 8
#define CUDA_CACHE_FILL_STREAMS 3
#define GGML_INTERNAL_OP_PARAMS 8

struct uint3 { unsigned int x, y, z; };
struct dim3 {
    unsigned int x, y, z;
    constexpr dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1) : x(vx), y(vy), z(vz) {}
};

static const uint3 threadIdx{0, 0, 0};
static const uint3 blockIdx{0, 0, 0};
static const dim3  blockDim{256, 1, 1};
static const dim3  gridDim{1, 1, 1};

static inline void __syncthreads() {}
static inline void __threadfence_system() {}

template <typename T>
static inline T atomicAdd(T * addr, T val) {
    T old = *addr;
    *addr = old + val;
    return old;
}

template <typename T>
static inline T atomicOr(T * addr, T val) {
    T old = *addr;
    *addr = old | val;
    return old;
}

typedef void * cudaStream_t;
typedef void * cudaEvent_t;
typedef int cudaError_t;
typedef int CUresult;
typedef void * CUstream;
typedef unsigned long long CUdeviceptr;
typedef unsigned long long cudaGraphConditionalHandle;

static constexpr CUresult CUDA_SUCCESS = 0;
static constexpr unsigned int CU_STREAM_WAIT_VALUE_EQ = 0;
static constexpr unsigned int cudaEventDisableTiming = 2;
static constexpr unsigned int cudaHostTaskSpinWait = 1;

static inline cudaError_t cudaGetLastError() { return 0; }
static inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t *, unsigned int) { return 0; }
static inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { return 0; }
static inline cudaError_t cudaLaunchHostFunc(cudaStream_t, void (*)(void *), void *) { return 0; }
static inline cudaError_t cudaLaunchHostFunc_v2(cudaStream_t, void (*)(void *), void *, unsigned int) { return 0; }
static inline CUresult cuStreamWaitValue32(CUstream, CUdeviceptr, uint32_t, unsigned int) { return CUDA_SUCCESS; }
static inline void cudaGraphSetConditional(cudaGraphConditionalHandle, unsigned int) {}

#define CUDA_CHECK(err) do { (void)(err); } while (0)

// Exact upstream llama.cpp @ 7635c1fd cache_state layout (no n_hot member).
struct cache_state {
    int32_t * map;
    int32_t * key_of;
    int32_t * prev;
    int32_t * next;
    int32_t * list_of;
    int32_t * head;
    int32_t * tail;
    int32_t * n_filled;
    int32_t * log;
    int32_t   n_slots;
    int32_t   n_class;
};

enum ggml_type {
    GGML_TYPE_F32 = 0,
    GGML_TYPE_F16 = 1,
    GGML_TYPE_I32 = 24,
};

struct ggml_tensor {
    ggml_type type;
    int64_t ne[4];
    size_t nb[4];
    int32_t op_params[16];
    ggml_tensor * src[10];
    void * data;
};

static inline int64_t ggml_nelements(const ggml_tensor * t) { return t ? t->ne[0] * t->ne[1] : 0; }
static inline int64_t ggml_nrows(const ggml_tensor * t) { return t ? t->ne[1] : 0; }
static inline bool ggml_is_contiguous(const ggml_tensor * t) { return t != nullptr; }

struct ggml_cuda_internal_async {
    struct t4x2_host_bind { char * host; unsigned long long db_dev; uint32_t req_id; };
    std::unordered_map<const ggml_tensor *, t4x2_host_bind> t4x2_bound_assign;
    bool t4x2_wait_pending = false;
    bool t4x2_fused_fills_active = false;
    bool t4x2_has_non_direct = false;
};

struct ggml_backend_cuda_context {
    int device = 0;
    ggml_cuda_internal_async * internal_async = nullptr;
    cudaStream_t stream() const { return nullptr; }
};

struct ggml_cuda_kernel_launch_params {
    ggml_cuda_kernel_launch_params(dim3, dim3, size_t, cudaStream_t) {}
};

template <typename Fn, typename... Args>
static inline void ggml_cuda_kernel_launch(Fn && fn, const ggml_cuda_kernel_launch_params &, Args &&... args) {
    fn(std::forward<Args>(args)...);
}
`
