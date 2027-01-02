#include "role_doorbell_pool.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

using namespace t4x2;

namespace {

int failures = 0;

void check(bool cond, const std::string & msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        ++failures;
    }
}

struct SyntheticLayer {
    int32_t n_expert = 64;
    int32_t n_hot    = 24;
    int ring_rows    = 32;
    size_t shard_bytes = 4096;
    bool present[4]  = {true, true, true, false};

    std::vector<uint8_t> cold[4];
    std::vector<uint8_t> ring[4];
    std::vector<int32_t> rowmap[4];
    std::vector<uint8_t> ref_ring[4];
    std::vector<int32_t> ref_rowmap[4];
    std::vector<uint8_t> args;

    RoleLayerDesc desc{};
    RoleLayerDesc ref_desc{};

    void init(const bool roles[4], size_t shard = 4096, int32_t ne = 64, int32_t nh = 24, int rrows = 32) {
        n_expert    = ne;
        n_hot       = nh;
        ring_rows   = rrows;
        shard_bytes = shard;
        args.assign(16384, 0);
        desc     = {};
        ref_desc = {};
        desc.n_expert = ref_desc.n_expert = n_expert;
        desc.n_hot = ref_desc.n_hot = n_hot;

        const size_t n_cold = static_cast<size_t>(n_expert - n_hot);
        for (int r = 0; r < 4; ++r) {
            present[r]             = roles[r];
            desc.role_present[r]   = roles[r];
            ref_desc.role_present[r] = roles[r];
            if (!roles[r]) {
                continue;
            }
            cold[r].resize(n_cold * shard_bytes);
            for (size_t e = 0; e < n_cold; ++e) {
                const uint8_t tag = static_cast<uint8_t>((r * 53 + e * 17 + 7) & 0xff);
                std::memset(cold[r].data() + e * shard_bytes, tag, shard_bytes);
                // Stamp unique 4-byte pattern at start & end of each shard
                const uint32_t sig = static_cast<uint32_t>((r << 24) | (e << 8) | 0xA5u);
                std::memcpy(cold[r].data() + e * shard_bytes, &sig, sizeof(sig));
                std::memcpy(cold[r].data() + (e + 1) * shard_bytes - sizeof(sig), &sig, sizeof(sig));
            }
            ring[r].assign(static_cast<size_t>(ring_rows) * shard_bytes, 0xCC);
            ref_ring[r].assign(static_cast<size_t>(ring_rows) * shard_bytes, 0xCC);
            rowmap[r].assign(static_cast<size_t>(n_expert), -1);
            ref_rowmap[r].assign(static_cast<size_t>(n_expert), -1);

            desc.cold_src[r]    = cold[r].data();
            desc.ring_dst[r]    = ring[r].data();
            desc.rowmap[r]      = rowmap[r].data();
            desc.shard_bytes[r] = shard_bytes;
            desc.ring_rows[r]   = ring_rows;

            ref_desc.cold_src[r]    = cold[r].data();
            ref_desc.ring_dst[r]    = ref_ring[r].data();
            ref_desc.rowmap[r]      = ref_rowmap[r].data();
            ref_desc.shard_bytes[r] = shard_bytes;
            ref_desc.ring_rows[r]   = ring_rows;
        }
    }

    int active_role_count() const {
        int n = 0;
        for (int r = 0; r < 4; ++r) {
            if (present[r]) ++n;
        }
        return n;
    }

    void reset_outputs() {
        for (int r = 0; r < 4; ++r) {
            if (!present[r]) continue;
            std::fill(ring[r].begin(), ring[r].end(), 0xCC);
            std::fill(ref_ring[r].begin(), ref_ring[r].end(), 0xCC);
            std::fill(rowmap[r].begin(), rowmap[r].end(), -1);
            std::fill(ref_rowmap[r].begin(), ref_rowmap[r].end(), -1);
        }
    }

    void populate_assign_meta(const std::vector<int32_t> & plane1_misses, int32_t n_copy) {
        const int32_t n_ids = static_cast<int32_t>(plane1_misses.size());
        auto * hdr          = reinterpret_cast<int32_t *>(args.data());
        hdr[0]              = n_copy;
        hdr[1]              = n_ids;
        auto * meta         = reinterpret_cast<int32_t *>(args.data() + 64);
        std::memset(meta, 0, static_cast<size_t>(n_ids) * 4 * sizeof(int32_t));
        for (int i = 0; i < n_ids; ++i) {
            meta[i]             = i;
            meta[n_ids + i]     = plane1_misses[i];
            meta[2 * n_ids + i] = plane1_misses[i] < 0 ? i : -1;
            meta[3 * n_ids + i] = plane1_misses[i] >= 0 ? i : -1;
        }
    }

    void populate_stage_meta(const std::vector<int32_t> & plane1_stage, int32_t n_copy) {
        const int32_t cnt = static_cast<int32_t>(plane1_stage.size());
        auto * hdr        = reinterpret_cast<int32_t *>(args.data());
        hdr[0]            = n_copy;
        hdr[1]            = cnt;
        auto * meta       = reinterpret_cast<int32_t *>(args.data() + 64);
        std::memset(meta, 0, static_cast<size_t>(cnt) * 4 * sizeof(int32_t));
        for (int k = 0; k < cnt; ++k) {
            meta[k]           = n_hot + k;
            meta[cnt + k]     = plane1_stage[k];
            meta[2 * cnt + k] = -1;
            meta[3 * cnt + k] = plane1_stage[k] >= 0 ? n_hot + k : -1;
        }
    }

    bool verify_parity(const std::string & label) const {
        bool ok = true;
        for (int r = 0; r < 4; ++r) {
            if (!present[r]) continue;
            if (ring[r] != ref_ring[r]) {
                std::cerr << "FAIL: ring_base mismatch for " << label << " role=" << r << "\n";
                ++failures;
                ok = false;
            }
            if (rowmap[r] != ref_rowmap[r]) {
                std::cerr << "FAIL: rowmap_base mismatch for " << label << " role=" << r << "\n";
                ++failures;
                ok = false;
            }
        }
        return ok;
    }
};

void host_cb_trampoline(void * vp) {
    run_role_pipelined_host_cb(static_cast<RoleHostCbCtx *>(vp));
}

void test_parity_assign_and_staging_modes() {
    const bool configs[3][4] = {
        {false, false, true, true}, // 2-role (e.g. down + gate_up)
        {true, true, true, false},  // 3-role (e.g. gate + up + down)
        {true, true, true, true},   // 4-role
    };
    const char * names[3] = {"2-role", "3-role", "4-role"};

    for (int nt : {1, 2, 4}) {
        RoleCopyPool pool;
        pool.init(64, nt, 15);
        MemopDoorbellWorker worker;
        worker.start(15);

        for (int ci = 0; ci < 3; ++ci) {
            SyntheticLayer L;
            L.init(configs[ci], 4096, 64, 24, 32);

            // Assign mode with duplicates, hits (-1), and cold misses
            RoleHostCbCtx assign_ctx{};
            assign_ctx.pool       = &pool;
            assign_ctx.desc       = &L.desc;
            assign_ctx.args       = L.args.data();
            assign_ctx.stage_mode = 0;
            const uint32_t req_assign = worker.bind_request(host_cb_trampoline, &assign_ctx, L.args.data());

            const std::vector<int32_t> assign_misses = {25, -1, 40, 25, 63, 30, 41, 40, -1, 55};
            L.populate_assign_meta(assign_misses, 8);
            run_serial_reference_host_cb(L.ref_desc, L.args.data(), 0);
            worker.ring(req_assign, 8);
            const int n_roles = L.active_role_count();
            for (int k = 0; k < n_roles; ++k) {
                worker.wait_geq(static_cast<uint32_t>(k + 1));
            }
            worker.wait_geq(kDoorbellDone);
            L.verify_parity(std::string("assign/") + names[ci] + "/t=" + std::to_string(nt));

            // Staging mode with -1 skipped slots and cold experts
            L.reset_outputs();
            RoleHostCbCtx stage_ctx{};
            stage_ctx.pool       = &pool;
            stage_ctx.desc       = &L.desc;
            stage_ctx.args       = L.args.data();
            stage_ctx.stage_mode = 1;
            const uint32_t req_stage = worker.bind_request(host_cb_trampoline, &stage_ctx, L.args.data());

            std::vector<int32_t> stage_plane(24, -1);
            stage_plane[0]  = 24;
            stage_plane[3]  = 27;
            stage_plane[7]  = 31;
            stage_plane[12] = 36;
            stage_plane[19] = 43;
            stage_plane[23] = 47;
            L.populate_stage_meta(stage_plane, 6);
            run_serial_reference_host_cb(L.ref_desc, L.args.data(), 1);
            worker.ring(req_stage, 6);
            for (int k = 0; k < n_roles; ++k) {
                worker.wait_geq(static_cast<uint32_t>(k + 1));
            }
            worker.wait_geq(kDoorbellDone);
            L.verify_parity(std::string("stage/") + names[ci] + "/t=" + std::to_string(nt));
        }

        worker.shutdown();
        pool.shutdown();
    }
}

void test_all_hit_zero_wakeup_no_deadlock() {
    RoleCopyPool pool;
    pool.init(64, 2, 15);
    MemopDoorbellWorker worker;
    worker.start(15);

    check(worker.db[1] == kDoorbellDone, "db[1] initialized to 4u");

    const bool roles4[4] = {true, true, true, true};
    SyntheticLayer L;
    L.init(roles4, 2048, 64, 24, 32);

    RoleHostCbCtx ctx{};
    ctx.pool       = &pool;
    ctx.desc       = &L.desc;
    ctx.args       = L.args.data();
    ctx.stage_mode = 0;
    const uint32_t req = worker.bind_request(host_cb_trampoline, &ctx, L.args.data());

    // All-hit layer: n_copy == 0 must leave db[1] at 4u and never wake host worker.
    L.populate_assign_meta({-1, -1, -1, -1}, 0);
    worker.ring(req, 0);
    for (uint32_t k = 0; k < 4; ++k) {
        const uint32_t obs = worker.wait_geq(k + 1u);
        check(obs == kDoorbellDone, "all-hit GEQ wait sees sentinel 4u");
    }
    // async_join fallback also waits for 4u with GEQ and must pass immediately.
    check(worker.wait_geq(kDoorbellDone) == kDoorbellDone, "all-hit async_join GEQ(4u) passes immediately");
    check(ctx.call_count.load() == 0, "all-hit layer causes zero host worker wakeups");

    // Staging mode all-hit
    ctx.stage_mode = 1;
    L.populate_stage_meta({-1, -1, -1, -1, -1, -1}, 0);
    worker.ring(req, 0);
    for (uint32_t k = 0; k < 4; ++k) {
        check(worker.wait_geq(k + 1u) == kDoorbellDone, "stage all-hit GEQ passes immediately");
    }
    check(ctx.call_count.load() == 0, "stage all-hit layer causes zero host worker wakeups");

    worker.shutdown();
    pool.shutdown();
}

// Regression test: db[1] advances monotonically per role (0 -> 1 -> 2 -> ... -> 4u),
// data for role k is fully visible when db[1] >= k+1, and resets to 4u on completion.
void test_monotonic_doorbell_regression() {
    RoleCopyPool pool;
    pool.init(64, 2, 15);
    MemopDoorbellWorker worker;
    worker.start(15);

    const bool configs[3][4] = {
        {true, false, true, false}, // 2-role
        {true, true, true, false},  // 3-role
        {true, true, true, true},   // 4-role
    };

    for (int ci = 0; ci < 3; ++ci) {
        SyntheticLayer L;
        // Larger shard (64 KiB) so role copies take measurable time and pipelined consumer observes intermediate values.
        L.init(configs[ci], 65536, 64, 24, 32);
        std::vector<int32_t> misses;
        for (int e = 24; e < 40; ++e) misses.push_back(e);
        L.populate_assign_meta(misses, static_cast<int32_t>(misses.size()));
        run_serial_reference_host_cb(L.ref_desc, L.args.data(), 0);

        RoleHostCbCtx ctx{};
        ctx.pool       = &pool;
        ctx.desc       = &L.desc;
        ctx.args       = L.args.data();
        ctx.stage_mode = 0;
        const uint32_t req = worker.bind_request(host_cb_trampoline, &ctx, L.args.data());

        // Map active fill index k -> global role id r
        std::vector<int> active_roles;
        for (int r = 0; r < 4; ++r) {
            if (configs[ci][r]) active_roles.push_back(r);
        }

        worker.ring(req, static_cast<int>(misses.size()));

        uint32_t prev_obs = 0u;
        for (size_t k = 0; k < active_roles.size(); ++k) {
            const uint32_t target = static_cast<uint32_t>(k + 1);
            const uint32_t obs    = worker.wait_geq(target);
            check(obs >= target, "db[1] >= k+1 on wait_geq return");
            check(obs >= prev_obs, "db[1] advances monotonically");
            prev_obs = obs;

            // Immediately verify role k's ring + rowmap data is already complete!
            const int r = active_roles[k];
            check(L.ring[r] == L.ref_ring[r], "role ring data visible as soon as db[1] >= k+1");
            check(L.rowmap[r] == L.ref_rowmap[r], "role rowmap visible as soon as db[1] >= k+1");
        }

        // Wait for final completion sentinel 4u (cache_join_fills / async_join)
        const uint32_t done_val = worker.wait_geq(kDoorbellDone);
        check(done_val == kDoorbellDone, "db[1] reaches sentinel 4u on completion");
    }

    // Also test async_join fallback when no cache_fill follows a fused host_call
    {
        const bool roles3[4] = {true, true, true, false};
        SyntheticLayer L;
        L.init(roles3, 4096, 64, 24, 32);
        L.populate_assign_meta({24, 25, 26, 27}, 4);
        run_serial_reference_host_cb(L.ref_desc, L.args.data(), 0);

        RoleHostCbCtx ctx{};
        ctx.pool       = &pool;
        ctx.desc       = &L.desc;
        ctx.args       = L.args.data();
        ctx.stage_mode = 0;
        const uint32_t req = worker.bind_request(host_cb_trampoline, &ctx, L.args.data());

        worker.ring(req, 4);
        // No per-role cache_fill waits; only async_join waiting on 4u GEQ
        check(worker.wait_geq(kDoorbellDone) == kDoorbellDone, "async_join GEQ(4u) unblocks without cache_fill");
        L.verify_parity("async_join_no_fill");
    }

    worker.shutdown();
    pool.shutdown();
}

void test_back_to_back_mixed_stress() {
    RoleCopyPool pool;
    pool.init(64, 4, 15);
    MemopDoorbellWorker worker;
    worker.start(15);

    const bool configs[3][4] = {
        {false, false, true, true}, // 2-role
        {true, true, true, false},  // 3-role
        {true, true, true, true},   // 4-role
    };

    SyntheticLayer layers[3];
    RoleHostCbCtx assign_ctxs[3];
    RoleHostCbCtx stage_ctxs[3];
    uint32_t assign_reqs[3];
    uint32_t stage_reqs[3];

    for (int i = 0; i < 3; ++i) {
        layers[i].init(configs[i], 2048, 64, 24, 32);
        assign_ctxs[i].pool       = &pool;
        assign_ctxs[i].desc       = &layers[i].desc;
        assign_ctxs[i].args       = layers[i].args.data();
        assign_ctxs[i].stage_mode = 0;
        assign_reqs[i] = worker.bind_request(host_cb_trampoline, &assign_ctxs[i], layers[i].args.data());

        stage_ctxs[i].pool       = &pool;
        stage_ctxs[i].desc       = &layers[i].desc;
        stage_ctxs[i].args       = layers[i].args.data();
        stage_ctxs[i].stage_mode = 1;
        stage_reqs[i] = worker.bind_request(host_cb_trampoline, &stage_ctxs[i], layers[i].args.data());
    }

    for (int iter = 0; iter < 150; ++iter) {
        const int li = iter % 3;
        SyntheticLayer & L = layers[li];
        L.reset_outputs();
        if (iter % 5 == 0) {
            // All-hit layer
            L.populate_assign_meta({-1, -1, -1, -1}, 0);
            worker.ring(assign_reqs[li], 0);
            for (int k = 0; k < L.active_role_count(); ++k) {
                check(worker.wait_geq(static_cast<uint32_t>(k + 1)) == kDoorbellDone, "stress all-hit sentinel");
            }
            check(worker.wait_geq(kDoorbellDone) == kDoorbellDone, "stress all-hit join");
        } else if (iter % 2 == 0) {
            std::vector<int32_t> misses;
            const int cnt = 2 + (iter % 6);
            for (int m = 0; m < cnt; ++m) {
                misses.push_back(24 + ((iter * 7 + m * 3) % 40));
            }
            L.populate_assign_meta(misses, cnt);
            run_serial_reference_host_cb(L.ref_desc, L.args.data(), 0);
            worker.ring(assign_reqs[li], cnt);
            for (int k = 0; k < L.active_role_count(); ++k) {
                worker.wait_geq(static_cast<uint32_t>(k + 1));
            }
            worker.wait_geq(kDoorbellDone);
            L.verify_parity("stress_assign_iter_" + std::to_string(iter));
        } else {
            std::vector<int32_t> st(16, -1);
            int n_copy = 0;
            for (int k = 0; k < 16; ++k) {
                if (((iter + k) % 3) == 0) {
                    st[k] = 24 + ((iter + k) % 40);
                    n_copy++;
                }
            }
            L.populate_stage_meta(st, n_copy);
            run_serial_reference_host_cb(L.ref_desc, L.args.data(), 1);
            worker.ring(stage_reqs[li], n_copy);
            for (int k = 0; k < L.active_role_count(); ++k) {
                worker.wait_geq(static_cast<uint32_t>(k + 1));
            }
            worker.wait_geq(kDoorbellDone);
            L.verify_parity("stress_stage_iter_" + std::to_string(iter));
        }
    }

    worker.shutdown();
    pool.shutdown();
}

void test_adaptive_spin_wakeup_latency() {
    MemopDoorbellWorker worker;
    worker.start(15); // 15 ms spin window (default)

    std::atomic<int> fired{0};
    auto noop_cb = [](void * vp) {
        static_cast<std::atomic<int> *>(vp)->fetch_add(1, std::memory_order_relaxed);
    };
    const uint32_t req = worker.bind_request(noop_cb, &fired, nullptr);

    // Warm up once
    worker.ring(req, 1);
    worker.wait_geq(kDoorbellDone);

    // Wait 3 ms (> old 1 ms sleep threshold, < new 15 ms adaptive spin window)
    std::this_thread::sleep_for(std::chrono::milliseconds(3));
    const auto t0 = std::chrono::steady_clock::now();
    worker.ring(req, 1);
    worker.wait_geq(kDoorbellDone);
    const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - t0).count();

    check(fired.load() == 2, "adaptive spin fired both callbacks");
    // Should wake immediately without a 200 us sleep (allow generous 5 ms ceiling for loaded CI hosts,
    // while logging exact measured us).
    std::cout << "Adaptive spin wakeup after 3 ms gap: " << elapsed_us << " us\n";
    check(elapsed_us < 5000, "adaptive spin wakeup completed promptly");

    worker.shutdown();
}

} // namespace

int main() {
    test_parity_assign_and_staging_modes();
    test_all_hit_zero_wakeup_no_deadlock();
    test_monotonic_doorbell_regression();
    test_back_to_back_mixed_stress();
    test_adaptive_spin_wakeup_latency();

    if (failures == 0) {
        std::cout << "PASS: test_role_doorbell_pipeline (all checks passed)\n";
        return 0;
    }
    std::cerr << "FAIL: test_role_doorbell_pipeline (" << failures << " failures)\n";
    return 1;
}
