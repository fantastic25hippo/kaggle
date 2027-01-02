#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#endif

namespace t4x2 {

static constexpr uint32_t kDoorbellDone     = 4u;
static constexpr uint64_t kDoorbellAckMagic = 0x5434583244423100ULL;
static constexpr size_t   kMaxReqSlots      = 2048;

inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

// Persistent per-device host copy thread pool matching src/t4x2-tp-moe-cache.cpp.
// Zero heap allocations and zero thread spawns during decode/prefill.
struct RoleCopyPool {
    struct JobDesc {
        const uint8_t * cold_src = nullptr;
        uint8_t * ring_dst       = nullptr;
        int32_t * rowmap         = nullptr;
        size_t count             = 0;
        size_t shard_bytes       = 0;
        int32_t n_hot            = 0;
        int active_threads       = 1;
    };

    int n_threads = 1;
    long spin_ms  = 15;
    std::vector<std::thread> helpers;
    std::vector<int32_t> uniq_buf;
    std::vector<int32_t> copy_experts;
    std::vector<int32_t> copy_rows;
    JobDesc job{};
    alignas(64) std::atomic<uint64_t> job_gen{0};
    alignas(64) std::atomic<uint32_t> helpers_done{0};
    std::atomic<bool> stop{false};

    ~RoleCopyPool() { shutdown(); }

    static void copy_slice(const JobDesc & j, const int32_t * experts, const int32_t * rows, int tid) {
        const size_t start = (j.count * static_cast<size_t>(tid)) / static_cast<size_t>(j.active_threads);
        const size_t end   = (j.count * static_cast<size_t>(tid + 1)) / static_cast<size_t>(j.active_threads);
        for (size_t idx = start; idx < end; ++idx) {
            const int32_t e   = experts[idx];
            const int32_t row = rows[idx];
            j.rowmap[e]       = row;
            std::memcpy(j.ring_dst + static_cast<size_t>(row) * j.shard_bytes,
                        j.cold_src + static_cast<size_t>(e - j.n_hot) * j.shard_bytes,
                        j.shard_bytes);
        }
    }

    void worker_loop(int tid) {
        using clk               = std::chrono::steady_clock;
        const auto spin_window  = std::chrono::milliseconds(spin_ms);
        const auto yield_window = spin_window + std::chrono::milliseconds(1);
        uint64_t seen_gen       = 0;
        clk::time_point last    = clk::now();
        while (!stop.load(std::memory_order_acquire)) {
            const uint64_t gen = job_gen.load(std::memory_order_acquire);
            if (gen != seen_gen) {
                seen_gen = gen;
                if (tid < job.active_threads) {
                    copy_slice(job, copy_experts.data(), copy_rows.data(), tid);
                    helpers_done.fetch_add(1u, std::memory_order_acq_rel);
                }
                last = clk::now();
                continue;
            }
            const auto idle = clk::now() - last;
            if (idle < spin_window) {
                cpu_relax();
                continue;
            }
            if (idle < yield_window) {
                std::this_thread::yield();
                continue;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }

    void init(size_t max_experts, int requested_threads = 2, long requested_spin_ms = 15) {
        shutdown();
        const size_t cap = std::max<size_t>(1024, max_experts);
        uniq_buf.resize(cap);
        copy_experts.resize(cap);
        copy_rows.resize(cap);
        n_threads = std::max(1, std::min(8, requested_threads));
        spin_ms   = std::max(0L, requested_spin_ms);
        stop.store(false, std::memory_order_release);
        job_gen.store(0u, std::memory_order_relaxed);
        helpers.reserve(static_cast<size_t>(n_threads - 1));
        for (int tid = 1; tid < n_threads; ++tid) {
            helpers.emplace_back(&RoleCopyPool::worker_loop, this, tid);
        }
    }

    void run(const uint8_t * cold_src, uint8_t * ring_dst, int32_t * rowmap,
             size_t count, size_t shard_bytes, int32_t n_hot) {
        if (count == 0) {
            return;
        }
        const int active   = std::min<int>(n_threads, static_cast<int>(count));
        job.cold_src       = cold_src;
        job.ring_dst       = ring_dst;
        job.rowmap         = rowmap;
        job.count          = count;
        job.shard_bytes    = shard_bytes;
        job.n_hot          = n_hot;
        job.active_threads = active;
        if (active <= 1) {
            copy_slice(job, copy_experts.data(), copy_rows.data(), 0);
            return;
        }
        const uint32_t need_helpers = static_cast<uint32_t>(active - 1);
        helpers_done.store(0u, std::memory_order_relaxed);
        job_gen.fetch_add(1u, std::memory_order_release);
        copy_slice(job, copy_experts.data(), copy_rows.data(), 0);
        while (helpers_done.load(std::memory_order_acquire) < need_helpers) {
            cpu_relax();
        }
    }

    void shutdown() {
        if (!helpers.empty()) {
            stop.store(true, std::memory_order_release);
            for (auto & t : helpers) {
                if (t.joinable()) {
                    t.join();
                }
            }
            helpers.clear();
        }
    }
};

struct RoleLayerDesc {
    bool role_present[4]        = {false, false, false, false};
    const uint8_t * cold_src[4] = {nullptr, nullptr, nullptr, nullptr};
    uint8_t * ring_dst[4]       = {nullptr, nullptr, nullptr, nullptr};
    int32_t * rowmap[4]         = {nullptr, nullptr, nullptr, nullptr};
    size_t shard_bytes[4]       = {0, 0, 0, 0};
    int ring_rows[4]            = {0, 0, 0, 0};
    int32_t n_expert            = 0;
    int32_t n_hot               = 0;
};

struct RoleHostCbCtx {
    RoleCopyPool * pool  = nullptr;
    RoleLayerDesc * desc = nullptr;
    uint8_t * args       = nullptr;
    int32_t stage_mode   = 0; // 0 = assign mode, 1 = staging mode
    std::atomic<uint64_t> miss_count{0};
    std::atomic<uint64_t> miss_bytes{0};
    std::atomic<uint64_t> spill_count{0};
    std::atomic<uint64_t> call_count{0};
};

inline void run_role_pipelined_host_cb(RoleHostCbCtx * c) {
    c->call_count.fetch_add(1u, std::memory_order_relaxed);
    const RoleLayerDesc & d = *c->desc;
    RoleCopyPool & pool     = *c->pool;
    const int32_t * raw     = reinterpret_cast<const int32_t *>(c->args + 64);
    const int32_t nid       = reinterpret_cast<const int32_t *>(c->args)[1];

    uint32_t * db_ack = nullptr;
    {
        uint64_t magic = 0;
        std::memcpy(&magic, c->args + 16, sizeof(magic));
        if (magic == kDoorbellAckMagic) {
            uintptr_t ptr_val = 0;
            std::memcpy(&ptr_val, c->args + 8, sizeof(ptr_val));
            db_ack = reinterpret_cast<uint32_t *>(ptr_val);
        }
    }
    auto signal_role_done = [&](uint32_t role_count) {
        if (db_ack != nullptr) {
            __atomic_thread_fence(__ATOMIC_RELEASE);
            if (role_count >= kDoorbellDone) {
                __atomic_store_n(&db_ack[1], 1u, __ATOMIC_RELAXED);
                __atomic_store_n(&db_ack[0], kDoorbellDone, __ATOMIC_RELEASE);
            } else {
                __atomic_store_n(&db_ack[0], role_count, __ATOMIC_RELEASE);
            }
        }
    };

    if (c->stage_mode == 1) {
        const int cnt          = std::max(0, static_cast<int>(nid));
        const size_t max_items = pool.copy_experts.size();
        size_t n_items         = 0;
        for (int k = 0; k < cnt; ++k) {
            const int32_t e = raw[cnt + k];
            if (e < 0 || e >= d.n_expert) {
                continue;
            }
            if (e < d.n_hot) {
                continue;
            }
            if (n_items < max_items) {
                pool.copy_experts[n_items] = e;
                pool.copy_rows[n_items]    = static_cast<int32_t>(k);
                n_items++;
            }
        }
        uint64_t n_bytes   = 0;
        uint32_t role_done = 0;
        for (int r = 0; r < 4; ++r) {
            if (!d.role_present[r]) {
                continue;
            }
            pool.run(d.cold_src[r], d.ring_dst[r], d.rowmap[r], n_items, d.shard_bytes[r], d.n_hot);
            n_bytes += static_cast<uint64_t>(n_items) * static_cast<uint64_t>(d.shard_bytes[r]);
            signal_role_done(++role_done);
        }
        c->miss_count.fetch_add(n_items, std::memory_order_relaxed);
        c->miss_bytes.fetch_add(n_bytes, std::memory_order_relaxed);
        return;
    }

    const int32_t n_ids   = nid;
    const size_t max_uniq = pool.uniq_buf.size();
    size_t n_uniq         = 0;
    size_t n_items        = 0;
    for (int i = 0; i < n_ids; ++i) {
        const int32_t e = raw[n_ids + i];
        if (e < 0 || e >= d.n_expert) {
            continue;
        }
        bool dup = false;
        for (size_t u = 0; u < n_uniq; ++u) {
            if (pool.uniq_buf[u] == e) {
                dup = true;
                break;
            }
        }
        if (!dup && n_uniq < max_uniq) {
            const size_t k   = n_uniq++;
            pool.uniq_buf[k] = e;
            if (e >= d.n_hot) {
                pool.copy_experts[n_items] = e;
                pool.copy_rows[n_items]    = static_cast<int32_t>(k);
                n_items++;
            }
        }
    }
    uint64_t n_bytes   = 0;
    uint32_t role_done = 0;
    for (int r = 0; r < 4; ++r) {
        if (!d.role_present[r]) {
            continue;
        }
        if (n_uniq > static_cast<size_t>(d.ring_rows[r])) {
            c->spill_count.fetch_add(n_uniq, std::memory_order_relaxed);
            signal_role_done(++role_done);
            continue;
        }
        pool.run(d.cold_src[r], d.ring_dst[r], d.rowmap[r], n_items, d.shard_bytes[r], d.n_hot);
        n_bytes += static_cast<uint64_t>(n_items) * static_cast<uint64_t>(d.shard_bytes[r]);
        signal_role_done(++role_done);
    }
    c->miss_count.fetch_add(n_uniq, std::memory_order_relaxed);
    c->miss_bytes.fetch_add(n_bytes, std::memory_order_relaxed);
}

// Serial reference implementation matching the pre-change host_cb.
inline void run_serial_reference_host_cb(const RoleLayerDesc & d, const uint8_t * args, int32_t stage_mode) {
    const int32_t * raw = reinterpret_cast<const int32_t *>(args + 64);
    const int32_t nid   = reinterpret_cast<const int32_t *>(args)[1];
    if (stage_mode == 1) {
        const int cnt = std::max(0, static_cast<int>(nid));
        for (int r = 0; r < 4; ++r) {
            if (!d.role_present[r]) {
                continue;
            }
            for (int k = 0; k < cnt; ++k) {
                const int32_t e = raw[cnt + k];
                if (e < 0 || e >= d.n_expert || e < d.n_hot) {
                    continue;
                }
                d.rowmap[r][e] = static_cast<int32_t>(k);
                std::memcpy(d.ring_dst[r] + static_cast<size_t>(k) * d.shard_bytes[r],
                            d.cold_src[r] + static_cast<size_t>(e - d.n_hot) * d.shard_bytes[r],
                            d.shard_bytes[r]);
            }
        }
        return;
    }
    std::vector<int32_t> uniq;
    for (int i = 0; i < nid; ++i) {
        const int32_t e = raw[nid + i];
        if (e >= 0 && e < d.n_expert && std::find(uniq.begin(), uniq.end(), e) == uniq.end()) {
            uniq.push_back(e);
        }
    }
    for (int r = 0; r < 4; ++r) {
        if (!d.role_present[r]) {
            continue;
        }
        if (uniq.size() > static_cast<size_t>(d.ring_rows[r])) {
            continue;
        }
        for (size_t k = 0; k < uniq.size(); ++k) {
            const int32_t e = uniq[k];
            if (e < d.n_hot) {
                continue;
            }
            d.rowmap[r][e] = static_cast<int32_t>(k);
            std::memcpy(d.ring_dst[r] + k * d.shard_bytes[r],
                        d.cold_src[r] + static_cast<size_t>(e - d.n_hot) * d.shard_bytes[r],
                        d.shard_bytes[r]);
        }
    }
}

// Host-side model of t4x2_memop_worker + lock-free t4x2_req_table + db[0..2].
struct MemopDoorbellWorker {
    struct HostRequest {
        void (*fn)(void *) = nullptr;
        void * user        = nullptr;
    };

    alignas(64) uint32_t db[3] = {0u, kDoorbellDone, 0u};
    std::atomic<HostRequest *> req_table[kMaxReqSlots]{};
    std::vector<HostRequest> owned_reqs;
    std::mutex bind_mtx;
    std::thread worker;
    std::atomic<bool> stop{false};
    long spin_ms = 15;

    ~MemopDoorbellWorker() { shutdown(); }

    void start(long requested_spin_ms = 15) {
        shutdown();
        spin_ms = std::max(0L, requested_spin_ms);
        db[0]   = 0u;
        db[1]   = kDoorbellDone;
        db[2]   = 0u;
        stop.store(false, std::memory_order_release);
        worker = std::thread(&MemopDoorbellWorker::loop, this);
    }

    uint32_t bind_request(void (*fn)(void *), void * user, uint8_t * args_hdr) {
        std::lock_guard<std::mutex> lk(bind_mtx);
        if (owned_reqs.capacity() == 0) {
            owned_reqs.reserve(kMaxReqSlots);
        }
        owned_reqs.push_back({fn, user});
        const uint32_t req_id = static_cast<uint32_t>(owned_reqs.size());
        if (req_id > 0 && req_id <= kMaxReqSlots) {
            req_table[req_id - 1].store(&owned_reqs[req_id - 1], std::memory_order_release);
        }
        if (args_hdr != nullptr) {
            const uintptr_t ack_ptr = reinterpret_cast<uintptr_t>(&db[1]);
            const uint64_t magic    = kDoorbellAckMagic;
            std::memcpy(args_hdr + 8, &ack_ptr, sizeof(ack_ptr));
            std::memcpy(args_hdr + 16, &magic, sizeof(magic));
        }
        return req_id;
    }

    // Simulates cache_assign / t4x2_stage_cold_kernel doorbell trigger.
    void ring(uint32_t req_id, int n_copy) {
        if (n_copy <= 0) {
            return; // All-hit layer: leave db[1] at 4u, zero host wakeup.
        }
        __atomic_store_n(&db[1], 0u, __ATOMIC_RELEASE);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        __atomic_store_n(&db[0], req_id, __ATOMIC_RELEASE);
    }

    // Simulates cuStreamWaitValue32(..., target, CU_STREAM_WAIT_VALUE_GEQ).
    uint32_t wait_geq(uint32_t target) const {
        while (true) {
            const uint32_t v = __atomic_load_n(&db[1], __ATOMIC_ACQUIRE);
            if (v >= target) {
                return v;
            }
            cpu_relax();
        }
    }

    void shutdown() {
        if (worker.joinable()) {
            stop.store(true, std::memory_order_release);
            worker.join();
        }
    }

private:
    void loop() {
        using clk               = std::chrono::steady_clock;
        const auto spin_window  = std::chrono::milliseconds(spin_ms);
        const auto yield_window = spin_window + std::chrono::milliseconds(1);
        clk::time_point last    = clk::now();
        while (!stop.load(std::memory_order_acquire)) {
            const uint32_t id = __atomic_load_n(&db[0], __ATOMIC_ACQUIRE);
            if (id != 0) {
                __atomic_store_n(&db[0], 0u, __ATOMIC_RELAXED);
                __atomic_store_n(&db[2], 0u, __ATOMIC_RELAXED);
                HostRequest * req = nullptr;
                if (id <= kMaxReqSlots) {
                    req = req_table[id - 1].load(std::memory_order_acquire);
                }
                if (req != nullptr && req->fn != nullptr) {
                    req->fn(req->user);
                }
                if (__atomic_load_n(&db[2], __ATOMIC_ACQUIRE) == 0u) {
                    __atomic_thread_fence(__ATOMIC_RELEASE);
                    __atomic_store_n(&db[1], kDoorbellDone, __ATOMIC_RELEASE);
                }
                last = clk::now();
                continue;
            }
            const auto idle = clk::now() - last;
            if (idle < spin_window) {
                cpu_relax();
                continue;
            }
            if (idle < yield_window) {
                std::this_thread::yield();
                continue;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }
};

} // namespace t4x2
