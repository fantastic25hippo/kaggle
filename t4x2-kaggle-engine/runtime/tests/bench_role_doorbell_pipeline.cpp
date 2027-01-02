#include "role_doorbell_pool.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace t4x2;

namespace {

struct BenchEnv {
    static constexpr int kNumRoles    = 3;
    static constexpr int32_t kNExpert = 512;
    static constexpr int32_t kNHot    = 276;
    static constexpr int kRingRows    = 96;
    static constexpr size_t kShard    = 327680; // ~320 KiB per role shard (realistic 95B IQ2_S TP=2 shard)

    std::vector<uint8_t> cold[4];
    std::vector<uint8_t> ring[4];
    std::vector<int32_t> rowmap[4];
    std::vector<uint8_t> args;
    RoleLayerDesc desc{};

    BenchEnv() {
        args.assign(16384, 0);
        desc.n_expert = kNExpert;
        desc.n_hot    = kNHot;
        const size_t n_cold = static_cast<size_t>(kNExpert - kNHot);
        for (int r = 0; r < kNumRoles; ++r) {
            desc.role_present[r] = true;
            cold[r].resize(n_cold * kShard, static_cast<uint8_t>(0x31 + r));
            ring[r].resize(static_cast<size_t>(kRingRows) * kShard, 0);
            rowmap[r].assign(static_cast<size_t>(kNExpert), -1);
            desc.cold_src[r]    = cold[r].data();
            desc.ring_dst[r]    = ring[r].data();
            desc.rowmap[r]      = rowmap[r].data();
            desc.shard_bytes[r] = kShard;
            desc.ring_rows[r]   = kRingRows;
        }
    }

    void setup_assign(int n_miss) {
        auto * hdr  = reinterpret_cast<int32_t *>(args.data());
        hdr[0]      = n_miss;
        hdr[1]      = n_miss;
        auto * meta = reinterpret_cast<int32_t *>(args.data() + 64);
        for (int i = 0; i < n_miss; ++i) {
            meta[i]              = i;
            meta[n_miss + i]     = kNHot + (i % (kNExpert - kNHot));
            meta[2 * n_miss + i] = -1;
            meta[3 * n_miss + i] = i;
        }
    }

    void setup_stage(int n_miss) {
        auto * hdr  = reinterpret_cast<int32_t *>(args.data());
        hdr[0]      = n_miss;
        hdr[1]      = n_miss;
        auto * meta = reinterpret_cast<int32_t *>(args.data() + 64);
        for (int k = 0; k < n_miss; ++k) {
            meta[k]              = kNHot + k;
            meta[n_miss + k]     = kNHot + (k % (kNExpert - kNHot));
            meta[2 * n_miss + k] = -1;
            meta[3 * n_miss + k] = kNHot + k;
        }
    }
};

struct BenchResult {
    double first_role_us = 0.0;
    double total_us      = 0.0;
    double bw_gbs        = 0.0;
};

void cb_entry(void * vp) {
    run_role_pipelined_host_cb(static_cast<RoleHostCbCtx *>(vp));
}

BenchResult run_serial(BenchEnv & env, int n_miss, int stage_mode, int iters) {
    if (stage_mode == 1) {
        env.setup_stage(n_miss);
    } else {
        env.setup_assign(n_miss);
    }
    // Warmup
    for (int i = 0; i < 3; ++i) {
        run_serial_reference_host_cb(env.desc, env.args.data(), stage_mode);
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        run_serial_reference_host_cb(env.desc, env.args.data(), stage_mode);
    }
    const double elapsed_ns = static_cast<double>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    const double avg_us = (elapsed_ns / static_cast<double>(iters)) / 1e3;
    const double bytes  = static_cast<double>(n_miss) * static_cast<double>(BenchEnv::kNumRoles) * static_cast<double>(BenchEnv::kShard);
    // Serial baseline has a single db[1]==1 barrier at the end of all roles, so first_role_us == total_us.
    return {avg_us, avg_us, (bytes / (avg_us * 1e-6)) / 1e9};
}

BenchResult run_pipelined(BenchEnv & env, int n_miss, int stage_mode, int n_threads, int iters) {
    if (stage_mode == 1) {
        env.setup_stage(n_miss);
    } else {
        env.setup_assign(n_miss);
    }
    RoleCopyPool pool;
    pool.init(BenchEnv::kNExpert, n_threads, 15);
    MemopDoorbellWorker worker;
    worker.start(15);

    RoleHostCbCtx ctx{};
    ctx.pool       = &pool;
    ctx.desc       = &env.desc;
    ctx.args       = env.args.data();
    ctx.stage_mode = stage_mode;
    const uint32_t req = worker.bind_request(cb_entry, &ctx, env.args.data());

    // Warmup
    for (int i = 0; i < 3; ++i) {
        worker.ring(req, n_miss);
        worker.wait_geq(kDoorbellDone);
    }

    double sum_first_ns = 0.0;
    double sum_total_ns = 0.0;
    for (int i = 0; i < iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        worker.ring(req, n_miss);
        worker.wait_geq(1u);
        const auto t1 = std::chrono::steady_clock::now();
        worker.wait_geq(kDoorbellDone);
        const auto t2 = std::chrono::steady_clock::now();
        sum_first_ns += static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
        sum_total_ns += static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t0).count());
    }

    worker.shutdown();
    pool.shutdown();

    const double first_us = (sum_first_ns / static_cast<double>(iters)) / 1e3;
    const double total_us = (sum_total_ns / static_cast<double>(iters)) / 1e3;
    const double bytes    = static_cast<double>(n_miss) * static_cast<double>(BenchEnv::kNumRoles) * static_cast<double>(BenchEnv::kShard);
    return {first_us, total_us, (bytes / (total_us * 1e-6)) / 1e9};
}

} // namespace

int main() {
    BenchEnv env;
    const unsigned hw = std::thread::hardware_concurrency();
    std::printf("T4X2 Host Copy & Role Doorbell Microbenchmark (3 roles x %zu KiB/shard, hw_threads=%u)\n",
                BenchEnv::kShard / 1024, hw);
    std::printf("%-14s %6s | %10s %10s %8s | %10s %10s %8s | %10s %10s %8s | %7s %7s\n",
                "workload", "misses",
                "ser_r0_us", "ser_tot_us", "ser_GB/s",
                "p2_r0_us", "p2_tot_us", "p2_GB/s",
                "p4_r0_us", "p4_tot_us", "p4_GB/s",
                "r0_x(p2)", "tot_x(p2)");
    std::printf("%s\n", std::string(134, '-').c_str());

    struct Case {
        const char * name;
        int n_miss;
        int stage_mode;
        int iters;
    };
    const Case cases[] = {
        {"decode_assign", 2, 0, 100},
        {"decode_assign", 4, 0, 80},
        {"decode_assign", 8, 0, 60},
        {"prefill_stage", 16, 1, 40},
        {"prefill_stage", 32, 1, 25},
        {"prefill_stage", 64, 1, 15},
    };

    for (const auto & tc : cases) {
        const BenchResult ser = run_serial(env, tc.n_miss, tc.stage_mode, tc.iters);
        const BenchResult p2  = run_pipelined(env, tc.n_miss, tc.stage_mode, 2, tc.iters);
        const BenchResult p4  = run_pipelined(env, tc.n_miss, tc.stage_mode, 4, tc.iters);
        std::printf("%-14s %6d | %10.1f %10.1f %8.2f | %10.1f %10.1f %8.2f | %10.1f %10.1f %8.2f | %6.2fx %6.2fx\n",
                    tc.name, tc.n_miss,
                    ser.first_role_us, ser.total_us, ser.bw_gbs,
                    p2.first_role_us, p2.total_us, p2.bw_gbs,
                    p4.first_role_us, p4.total_us, p4.bw_gbs,
                    ser.first_role_us / p2.first_role_us,
                    ser.total_us / p2.total_us);
    }
    return 0;
}
