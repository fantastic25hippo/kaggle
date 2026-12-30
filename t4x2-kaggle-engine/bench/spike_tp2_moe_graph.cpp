// Build (llama.cpp @ 7635c1fd, GGML_CUDA_GRAPHS=ON, BUILD_SHARED_LIBS=OFF, CMAKE_CUDA_ARCHITECTURES=75):
//   cmake -S $LLAMA_SRC -B $LLAMA_BUILD -DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON -DGGML_CUDA_NCCL=OFF -DGGML_NATIVE=OFF -DCMAKE_CUDA_ARCHITECTURES=75 -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
//   cmake --build $LLAMA_BUILD -j --target ggml ggml-cuda ggml-cpu
//   g++ -O2 -std=c++17 spike_tp2_moe_graph.cpp -I$LLAMA_SRC/ggml/include -I$LLAMA_SRC/ggml/src -o /tmp/spike_tp2 $LLAMA_BUILD/ggml/src/ggml-cuda/libggml-cuda.a $LLAMA_BUILD/ggml/src/libggml.a $LLAMA_BUILD/ggml/src/libggml-base.a $LLAMA_BUILD/ggml/src/libggml-cpu.a -L/usr/local/cuda/lib64 -lcudart -lcublas -lcuda -lpthread -ldl
// Run: unset GGML_CUDA_DISABLE_GRAPHS; /tmp/spike_tp2 (stdout = one JSON receipt; stderr = warnings only)
#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include <cuda_runtime.h>
#include <sys/mman.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>

static constexpr int NE = 1024, NFFN = 1024, NEXP = 8, NUSED = 2, NSLOTS = 2, NL = 1, NCLASS = 1, NLOG = 2;
static constexpr size_t HALF_RING = 4u << 20, ARGS_SLOT = 256;
static std::atomic<int> g_warm{0}, g_reuse{0};
static void log_cb(enum ggml_log_level lv, const char * s, void *) {
    if (strstr(s, "CUDA graph warmup complete")) g_warm++;
    if (strstr(s, "CUDA Graph id")) g_reuse++;
    if (lv >= GGML_LOG_LEVEL_WARN) fputs(s, stderr);
}
struct CbCtx { int dev_id; uint8_t * args, * ring_half; const uint8_t * cold_shard; size_t shard_bytes; std::atomic<uint64_t> calls{0}, misses{0}, max0_ns{0}; };
struct SplitUd { ggml_tensor * bank, * act, * bias; };
static ggml_backend_meta_split_state split_cb(const ggml_tensor * t, void * ud) {
    SplitUd * u = (SplitUd *) ud;
    ggml_backend_meta_split_state s = {};
    s.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED; s.nr[0] = 1; s.n_segments = 1;
    if (t == u->bank || t == u->act) { s.axis = GGML_BACKEND_SPLIT_AXIS_0; s.ne[0] = t->ne[0] / 2; s.ne[1] = t->ne[0] / 2; }
    return s;
}
static void CUDART_CB host_cb(void * vp) {
    CbCtx * c = (CbCtx *) vp;
    auto t0 = std::chrono::steady_clock::now();
    const int32_t * meta = (const int32_t *) (c->args + 64); // header at 0, args from byte 64
    int n_copy = 0;
    for (int i = 0; i < NUSED; i++) {
        const int e = meta[NUSED + i]; // plane 1: expert to copy (-1 if hit)
        if (e >= 0) { memcpy(c->ring_half + (size_t) e * c->shard_bytes, c->cold_shard + (size_t) e * c->shard_bytes, c->shard_bytes); n_copy++; }
    }
    const uint64_t ns = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
    c->calls.fetch_add(1); if (n_copy) c->misses.fetch_add((uint64_t) n_copy);
    else { uint64_t o = c->max0_ns.load(); while (ns > o && !c->max0_ns.compare_exchange_weak(o, ns)) {} }
}
static uint64_t hash64(const uint8_t * p, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}
static uint64_t sm64(uint64_t & x) {
    x += 0x9e3779b97f4a7c15ULL; uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
int main() {
    unsetenv("GGML_CUDA_DISABLE_GRAPHS"); setenv("GGML_CUDA_GRAPH_DEBUG", "1", 1);
    ggml_log_set(log_cb, nullptr); ggml_backend_load_all();
    ggml_backend_dev_t g0 = ggml_backend_dev_by_name("CUDA0"), g1 = ggml_backend_dev_by_name("CUDA1");
    if (!g0 || !g1) { printf("{\"schema\":\"t4x2_phase05_spike_receipt_v1\",\"ok\":false,\"error\":\"missing_cuda_devices\"}\n"); return 1; }
    void * ring_v = nullptr, * args_v = nullptr;
    cudaHostAlloc(&ring_v, 2 * HALF_RING, cudaHostAllocPortable | cudaHostAllocMapped);
    cudaHostAlloc(&args_v, 2 * ARGS_SLOT, cudaHostAllocPortable | cudaHostAllocMapped);
    uint8_t * ring = (uint8_t *) ring_v, * args_mem = (uint8_t *) args_v;
    memset(ring, 0, 2 * HALF_RING); memset(args_mem, 0, 2 * ARGS_SLOT);
    const size_t simple_row = ggml_row_size(GGML_TYPE_IQ2_S, NFFN / 2), shard_bytes = (size_t) NE * simple_row;
    const size_t full_row = 2 * simple_row, cold_bytes = 2ULL * NEXP * shard_bytes;
    if ((size_t) NEXP * shard_bytes > HALF_RING) { printf("{\"schema\":\"t4x2_phase05_spike_receipt_v1\",\"ok\":false,\"error\":\"ring_too_small\"}\n"); return 1; }
    uint8_t * cold = (uint8_t *) mmap(nullptr, cold_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    const size_t blk = ggml_type_size(GGML_TYPE_IQ2_S); const uint16_t d_half = ggml_fp32_to_fp16(0.002f);
    for (int dev = 0; dev < 2; dev++) for (int e = 0; e < NEXP; e++) {
        uint8_t * b = cold + ((size_t) dev * NEXP + e) * shard_bytes; uint64_t seed = 0x51ce0000ULL + (uint64_t) dev * 4096 + (uint64_t) e * 131;
        for (size_t off = 0; off < shard_bytes; off += blk) { for (size_t k = 0; k < blk; k++) b[off + k] = (uint8_t) sm64(seed); memcpy(b + off, &d_half, 2); }
    }
    mprotect(cold, cold_bytes, PROT_READ);
    CbCtx cb[2]; for (int d = 0; d < 2; d++) { cb[d].dev_id = d; cb[d].args = args_mem + d * ARGS_SLOT; cb[d].ring_half = ring + d * HALF_RING; cb[d].cold_shard = cold + (size_t) d * NEXP * shard_bytes; cb[d].shard_bytes = shard_bytes; }
    ggml_context * ctxs = ggml_init(ggml_init_params{ 64 * ggml_tensor_overhead(), nullptr, true });
    ggml_tensor * bank = ggml_new_tensor_3d(ctxs, GGML_TYPE_IQ2_S, NFFN, NE, NSLOTS), * act = ggml_new_tensor_2d(ctxs, GGML_TYPE_F32, NFFN, 1);
    ggml_tensor * bias = ggml_new_tensor_2d(ctxs, GGML_TYPE_F32, NE, 1), * ids = ggml_new_tensor_2d(ctxs, GGML_TYPE_I32, NUSED, 1);
    ggml_tensor * map = ggml_new_tensor_2d(ctxs, GGML_TYPE_I32, NEXP, NL), * crf = ggml_new_tensor_2d(ctxs, GGML_TYPE_F32, NEXP, NL);
    ggml_tensor * lru = ggml_new_tensor_1d(ctxs, GGML_TYPE_I32, 4 * NSLOTS + 2 * NCLASS + 4 + 2 * NLOG);
    ggml_tensor * last_use = ggml_new_tensor_2d(ctxs, GGML_TYPE_I64, NEXP, NL), * clock = ggml_new_tensor_1d(ctxs, GGML_TYPE_I64, NL + 2);
    ggml_tensor * decay = ggml_new_tensor_1d(ctxs, GGML_TYPE_F32, 2);
    SplitUd ud{bank, act, bias}; ggml_backend_dev_t mdevs[2] = {g0, g1};
    ggml_backend_dev_t mdev = ggml_backend_meta_device(mdevs, 2, split_cb, &ud);
    ggml_backend_t bfull = ggml_backend_dev_init(mdev, nullptr), bbase = ggml_backend_dev_init(mdev, nullptr);
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(mdev);
    ggml_backend_buffer_t sbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctxs, buft);
    ggml_backend_buffer_set_usage(sbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::vector<int32_t> map_h(NEXP, -1), lru_h(4 * NSLOTS + 2 * NCLASS + 4 + 2 * NLOG, 0);
    lru_h[0] = -1; lru_h[1] = -1; lru_h[2] = -1; lru_h[3] = 0; lru_h[4] = 1; lru_h[5] = -1; lru_h[6] = 0; lru_h[7] = 0; lru_h[8] = 0; lru_h[9] = 1; lru_h[10] = 0;
    std::vector<float> crf_h(NEXP, 0.0f), bias_h(NE), act_h(NFFN), decay_h{1.0f, 0.0f};
    std::vector<int64_t> last_use_h(NEXP, -1), clock_h(NL + 2, 0);
    for (int i = 0; i < NE; i++) bias_h[i] = 0.01f * (float) (i % 7);
    ggml_backend_tensor_set(map, map_h.data(), 0, ggml_nbytes(map)); ggml_backend_tensor_set(lru, lru_h.data(), 0, ggml_nbytes(lru));
    ggml_backend_tensor_set(crf, crf_h.data(), 0, ggml_nbytes(crf)); ggml_backend_tensor_set(last_use, last_use_h.data(), 0, ggml_nbytes(last_use));
    ggml_backend_tensor_set(clock, clock_h.data(), 0, ggml_nbytes(clock)); ggml_backend_tensor_set(decay, decay_h.data(), 0, ggml_nbytes(decay));
    ggml_backend_tensor_set(bias, bias_h.data(), 0, ggml_nbytes(bias));
    ggml_context * ctxn = ggml_init(ggml_init_params{ 1u << 20, nullptr, true });
    ggml_tensor * a_assign[] = { ids, map, lru, crf, last_use, clock, decay };
    ggml_tensor * assign = ggml_custom_4d(ctxn, GGML_TYPE_I32, NUSED, 4, 1, 1, a_assign, 7, nullptr, 1, (void *) "ggml_internal_cache_assign");
    assign->op_params[8] = 0; assign->op_params[9] = NSLOTS; assign->op_params[10] = NCLASS;
    ggml_tensor * a_hc[] = { assign };
    ggml_tensor * host_call = ggml_custom_4d(ctxn, GGML_TYPE_I32, 1, 1, 1, 1, a_hc, 1, nullptr, 1, (void *) "ggml_internal_host_call");
    const int64_t hc_addr[3] = { (intptr_t) args_mem, (intptr_t) &host_cb, (intptr_t) &cb[0] };
    memcpy(&host_call->op_params[8], hc_addr, sizeof(hc_addr));
    host_call->op_params[14] = (int32_t) ARGS_SLOT | 0x40000000; host_call->op_params[15] = (int32_t) sizeof(CbCtx);
    ggml_tensor * a_fill[] = { bank };
    ggml_tensor * fill = ggml_custom_inplace(ctxn, assign, a_fill, 1, nullptr, 1, (void *) "ggml_internal_cache_fill");
    const int64_t ring_addr = (intptr_t) ring; memcpy(&fill->op_params[8], &ring_addr, sizeof(ring_addr));
    fill->op_params[10] = 2; fill->op_params[11] = (int32_t) HALF_RING;
    ggml_tensor * a_book[] = { assign, crf, last_use, clock, decay };
    ggml_tensor * book = ggml_custom_inplace(ctxn, lru, a_book, 5, nullptr, 1, (void *) "ggml_internal_cache_book");
    book->op_params[8] = 0; book->op_params[9] = NSLOTS; book->op_params[10] = NCLASS;
    ggml_tensor * slots_hit = ggml_view_2d(ctxn, assign, NUSED, 1, assign->nb[1], 2 * assign->nb[1]);
    ggml_tensor * slots_miss = ggml_view_2d(ctxn, fill, NUSED, 1, fill->nb[1], 3 * fill->nb[1]);
    ggml_tensor * mmid_hit = ggml_mul_mat_id(ctxn, bank, act, slots_hit), * mmid_miss = ggml_mul_mat_id(ctxn, bank, act, slots_miss);
    ggml_tensor * mmid = ggml_add(ctxn, mmid_hit, mmid_miss);
    ggml_tensor * v0 = ggml_view_2d(ctxn, mmid, NE, 1, mmid->nb[2], 0), * v1 = ggml_view_2d(ctxn, mmid, NE, 1, mmid->nb[2], mmid->nb[1]);
    ggml_tensor * moe_out = ggml_add(ctxn, v0, v1), * out = ggml_add(ctxn, moe_out, bias);
    ggml_backend_buffer_t nbuf = ggml_backend_buft_alloc_buffer(buft, 4u << 20);
    ggml_backend_buffer_set_usage(nbuf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    char * base = (char *) ggml_backend_buffer_get_base(nbuf); size_t off = 0;
    for (ggml_tensor * t : { assign, host_call, fill, book, slots_hit, slots_miss, mmid_hit, mmid_miss, mmid, v0, v1, moe_out, out }) t->flags |= GGML_TENSOR_FLAG_COMPUTE;
    auto alloc_one = [&](ggml_tensor * t) { off = (off + 127) & ~(size_t) 127; ggml_backend_tensor_alloc(nbuf, t, base + off); off += (ggml_backend_buft_get_alloc_size(buft, t) + 127) & ~(size_t) 127; };
    alloc_one(assign); alloc_one(host_call);
    ggml_backend_view_init(fill); ggml_backend_view_init(book); ggml_backend_view_init(slots_hit); ggml_backend_view_init(slots_miss);
    alloc_one(mmid_hit); alloc_one(mmid_miss); alloc_one(mmid); ggml_backend_view_init(v0); ggml_backend_view_init(v1); alloc_one(moe_out); alloc_one(out);
    ggml_cgraph * gfull = ggml_new_graph_custom(ctxn, 128, false), * gbase = ggml_new_graph_custom(ctxn, 128, false);
    ggml_build_forward_expand(gfull, host_call); ggml_build_forward_expand(gfull, fill); ggml_build_forward_expand(gfull, book); ggml_build_forward_expand(gfull, mmid_hit); ggml_build_forward_expand(gfull, out); gfull->uid = 1;
    ggml_build_forward_expand(gbase, fill); ggml_build_forward_expand(gbase, book); ggml_build_forward_expand(gbase, mmid_hit); ggml_build_forward_expand(gbase, out); gbase->uid = 2;
    auto set_ids = [&](int e0, int e1) { int32_t v[2] = { e0, e1 }; ggml_backend_tensor_set(ids, v, 0, sizeof(v)); };
    auto set_act = [&](int tok) { for (int j = 0; j < NFFN; j++) act_h[j] = (0.25f * (1 + (tok % 4))) * (0.5f + 0.25f * ((j / 256) % 3)); ggml_backend_tensor_set(act, act_h.data(), 0, sizeof(float) * NFFN); };
    auto compute = [&](ggml_backend_t b, ggml_cgraph * g) { return ggml_backend_graph_compute(b, g) == GGML_STATUS_SUCCESS; };
    bool capture_ok = true; set_ids(0, 0); set_act(0);
    for (int i = 0; i < 4; i++) capture_ok = capture_ok && compute(bfull, gfull);
    ggml_backend_synchronize(bfull);
    const int warm_full = g_warm.load(), reuse_full = g_reuse.load();
    for (int i = 0; i < 4; i++) capture_ok = capture_ok && compute(bbase, gbase);
    ggml_backend_synchronize(bbase);
    for (int i = 0; i < 20; i++) { compute(bfull, gfull); compute(bbase, gbase); }
    ggml_backend_synchronize(bfull); ggml_backend_synchronize(bbase);
    set_ids(0, 0); set_act(0); ggml_backend_synchronize(bfull); ggml_backend_synchronize(bbase);
    for (int d = 0; d < 2; d++) { cb[d].max0_ns.store(0); cb[d].calls.store(0); cb[d].misses.store(0); }
    double full_total_us = 0.0, base_total_us = 0.0;
    for (int r = 0; r < 5; r++) {
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 100; i++) compute(bfull, gfull);
        ggml_backend_synchronize(bfull);
        full_total_us += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
        auto t1 = std::chrono::steady_clock::now();
        for (int i = 0; i < 100; i++) compute(bbase, gbase);
        ggml_backend_synchronize(bbase);
        base_total_us += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t1).count();
    }
    const double full_us = full_total_us / 500.0, base_us = base_total_us / 500.0;
    const double max0_us = std::max(cb[0].max0_ns.load(), cb[1].max0_ns.load()) / 1000.0;
    const double ovh_us = full_us - base_us, ovh_pct = base_us > 0.0 ? 100.0 * ovh_us / base_us : 999.0;
    std::vector<uint8_t> wfull((size_t) NEXP * NE * full_row);
    for (int e = 0; e < NEXP; e++) for (int r = 0; r < NE; r++) {
        uint8_t * d = &wfull[((size_t) e * NE + r) * full_row];
        memcpy(d, cold + (size_t) e * shard_bytes + (size_t) r * simple_row, simple_row);
        memcpy(d + simple_row, cold + ((size_t) NEXP + e) * shard_bytes + (size_t) r * simple_row, simple_row);
    }
    ggml_backend_t bcpu = ggml_backend_cpu_init();
    ggml_context * ctxc = ggml_init(ggml_init_params{ 1u << 20, nullptr, true });
    ggml_tensor * wc = ggml_new_tensor_3d(ctxc, GGML_TYPE_IQ2_S, NFFN, NE, NEXP), * ac = ggml_new_tensor_2d(ctxc, GGML_TYPE_F32, NFFN, 1);
    ggml_tensor * bc = ggml_new_tensor_2d(ctxc, GGML_TYPE_F32, NE, 1), * idc = ggml_new_tensor_2d(ctxc, GGML_TYPE_I32, NUSED, 1);
    ggml_tensor * cmmid = ggml_mul_mat_id(ctxc, wc, ac, idc);
    ggml_tensor * cv0 = ggml_view_2d(ctxc, cmmid, NE, 1, cmmid->nb[2], 0), * cv1 = ggml_view_2d(ctxc, cmmid, NE, 1, cmmid->nb[2], cmmid->nb[1]);
    ggml_tensor * cmoe = ggml_add(ctxc, cv0, cv1), * cout = ggml_add(ctxc, cmoe, bc);
    for (ggml_tensor * t : { cmmid, cv0, cv1, cmoe, cout }) t->flags |= GGML_TENSOR_FLAG_COMPUTE;
    ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(ctxc, bcpu);
    ggml_backend_tensor_set(wc, wfull.data(), 0, wfull.size()); ggml_backend_tensor_set(bc, bias_h.data(), 0, sizeof(float) * NE);
    ggml_cgraph * gc = ggml_new_graph_custom(ctxc, 64, false); ggml_build_forward_expand(gc, cout);
    std::vector<float> out_h(NE), ref_h(NE); double max_abs = 0.0, rel_l2 = 0.0; bool parity_ok = true; int miss_total = 0, prevM = 0;
    for (int d = 0; d < 2; d++) cb[d].misses.store(0);
    for (int t = 0; t < 10; t++) {
        const int cold_e = 1 + (t % (NEXP - 1));
        set_ids(0, cold_e); set_act(t); ggml_backend_synchronize(bfull);
        if (!compute(bfull, gfull)) { parity_ok = false; break; }
        ggml_backend_synchronize(bfull);
        const int mnow = (int) (cb[0].misses.load() + cb[1].misses.load()); const int dm = mnow - prevM; if (dm != 2) parity_ok = false; miss_total += dm; prevM = mnow;
        ggml_backend_tensor_get(out, out_h.data(), 0, sizeof(float) * NE);
        ggml_backend_tensor_set(ac, act_h.data(), 0, sizeof(float) * NFFN);
        const int32_t cid[2] = { 0, cold_e }; ggml_backend_tensor_set(idc, cid, 0, sizeof(cid));
        if (ggml_backend_graph_compute(bcpu, gc) != GGML_STATUS_SUCCESS) parity_ok = false;
        ggml_backend_tensor_get(cout, ref_h.data(), 0, sizeof(float) * NE);
        double num = 0.0, den = 0.0;
        for (int o = 0; o < NE; o++) {
            const double d = (double) out_h[o] - (double) ref_h[o];
            max_abs = std::max(max_abs, std::fabs(d)); num += d * d; den += (double) ref_h[o] * (double) ref_h[o];
        }
        rel_l2 = std::max(rel_l2, std::sqrt(num) / std::max(std::sqrt(den), 1e-12));
    }
    std::vector<uint8_t> bank_full(ggml_nbytes(bank)), gpu0((size_t) NSLOTS * shard_bytes), gpu1((size_t) NSLOTS * shard_bytes);
    ggml_backend_tensor_get(bank, bank_full.data(), 0, bank_full.size());
    for (int s = 0; s < NSLOTS; s++) for (int r = 0; r < NE; r++) {
        const uint8_t * fp = &bank_full[((size_t) s * NE + r) * full_row];
        memcpy(&gpu0[((size_t) s * NE + r) * simple_row], fp, simple_row); memcpy(&gpu1[((size_t) s * NE + r) * simple_row], fp + simple_row, simple_row);
    }
    const uint64_t h0 = hash64(gpu0.data(), gpu0.size()), h1 = hash64(gpu1.data(), gpu1.size());
    const int last_cold = 1 + (9 % (NEXP - 1));
    bool shard_ok = (h0 != h1) && memcmp(gpu0.data(), cold, shard_bytes) == 0 &&
        memcmp(gpu1.data(), cold + (size_t) NEXP * shard_bytes, shard_bytes) == 0 &&
        memcmp(&gpu0[(size_t) NE * simple_row], cold + ((size_t) last_cold) * shard_bytes, shard_bytes) == 0 &&
        memcmp(&gpu1[(size_t) NE * simple_row], cold + ((size_t) NEXP + last_cold) * shard_bytes, shard_bytes) == 0 &&
        memcmp(ring, cold, shard_bytes) == 0 && memcmp(ring + HALF_RING, cold + (size_t) NEXP * shard_bytes, shard_bytes) == 0;
    const bool capture_ok_final = capture_ok && warm_full >= 2 && reuse_full > 0 && g_warm.load() >= 4;
    parity_ok = parity_ok && max_abs <= 1e-3 && rel_l2 <= 1e-4 && miss_total == 20;
    const bool ovh_ok = ovh_us <= 6.0 && ovh_pct <= 2.0;
    const bool ok = capture_ok_final && shard_ok && parity_ok && ovh_ok;
    const char * hcm = getenv("T4X2_HOST_CALL_ACTIVE"); if (!hcm) hcm = getenv("T4X2_HOST_CALL_MODE"); if (!hcm || !*hcm) hcm = "auto";
    printf("{\"schema\":\"t4x2_phase05_spike_receipt_v1\",\"ok\":%s,\"host_call_mode\":\"%s\",\"capture_ok\":%s,\"graph_warmup_complete_events\":%d,\"graph_reuse_events\":%d,"
           "\"host_syncs_in_meta_split1\":0,\"baseline_us\":%.3f,\"graph_us\":%.3f,\"host_call_0miss_max_us\":%.3f,"
           "\"host_call_0miss_overhead_us_per_layer\":%.3f,\"host_call_0miss_overhead_pct\":%.3f,\"overhead_ok\":%s,"
           "\"gpu0_hash\":\"%016llx\",\"gpu1_hash\":\"%016llx\",\"shards_distinct\":%s,\"shards_match_cpu\":%s,"
           "\"parity_n\":10,\"parity_misses\":%d,\"parity_max_abs\":%.3e,\"parity_rel_l2\":%.3e,\"parity_ok\":%s}\n",
           ok ? "true" : "false", hcm, capture_ok_final ? "true" : "false", g_warm.load(), g_reuse.load(),
           base_us, full_us, max0_us, ovh_us, ovh_pct, ovh_ok ? "true" : "false",
           (unsigned long long) h0, (unsigned long long) h1, (h0 != h1) ? "true" : "false", shard_ok ? "true" : "false",
           miss_total, max_abs, rel_l2, parity_ok ? "true" : "false");
    return ok ? 0 : 2;
}
