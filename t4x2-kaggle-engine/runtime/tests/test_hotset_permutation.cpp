#include "hotset_permutation.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <new>
#include <random>
#include <sstream>
#include <string>
#include <vector>

// Global operator new hook to prove zero heap allocations during host_cb dedup.
namespace {
std::atomic<bool>     g_track_allocs{false};
std::atomic<uint64_t> g_alloc_count{0};
} // namespace

void * operator new(std::size_t sz) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    if (void * p = std::malloc(sz == 0 ? 1 : sz)) {
        return p;
    }
    throw std::bad_alloc();
}

void operator delete(void * p) noexcept {
    std::free(p);
}

void operator delete(void * p, std::size_t) noexcept {
    std::free(p);
}

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

static void test_identity_and_edge_cases() {
    std::string err;
    for (int32_t n_expert : {0, 1, 8, 512}) {
        for (int32_t n_hot : {0, 1, 4, 146, 277, 512, 600}) {
            t4x2_layer_hotset hs = t4x2_build_identity_hotset(n_expert, n_hot);
            CHECK(t4x2_validate_layer_hotset(hs, err));
            const int32_t want_hot = std::min(n_expert, n_hot);
            CHECK(hs.n_hot == want_hot);
            CHECK(hs.n_cold == n_expert - want_hot);
            for (int32_t e = 0; e < want_hot; ++e) {
                CHECK(hs.hot_slot_of[e] == e);
                CHECK(hs.hot_expert_of[e] == e);
                CHECK(hs.cold_idx_of[e] == -1);
            }
            for (int32_t e = want_hot; e < n_expert; ++e) {
                CHECK(hs.hot_slot_of[e] == -1);
                CHECK(hs.cold_idx_of[e] == e - want_hot);
                CHECK(hs.cold_expert_of[e - want_hot] == e);
            }
        }
    }
}

static void test_non_identity_permutation_and_partial_list() {
    const int32_t n_expert = 512;
    const int32_t n_hot = 277;

    // Full non-identity permutation (reverse + stride)
    std::vector<int32_t> prio;
    prio.reserve(n_expert);
    for (int32_t i = 0; i < n_expert; ++i) {
        prio.push_back((n_expert - 1 - i * 7 + n_expert * 7) % n_expert);
    }
    t4x2_layer_hotset hs;
    std::string err;
    CHECK(t4x2_build_layer_hotset(n_expert, n_hot, prio, hs, err));
    CHECK(t4x2_validate_layer_hotset(hs, err));
    CHECK(hs.n_hot == n_hot);
    CHECK(hs.n_cold == n_expert - n_hot);
    for (int32_t s = 0; s < n_hot; ++s) {
        const int32_t e = prio[s];
        CHECK(hs.hot_slot_of[e] == s);
        CHECK(hs.hot_expert_of[s] == e);
        CHECK(hs.cold_idx_of[e] == -1);
    }
    for (int32_t c = 0; c < hs.n_cold; ++c) {
        const int32_t e = prio[n_hot + c];
        CHECK(hs.hot_slot_of[e] == -1);
        CHECK(hs.cold_idx_of[e] == c);
        CHECK(hs.cold_expert_of[c] == e);
    }

    // Partial priority list (e.g. top-3 hot experts from sparse histogram)
    std::vector<int32_t> partial = {500, 300, 100};
    t4x2_layer_hotset hs_part;
    CHECK(t4x2_build_layer_hotset(512, 4, partial, hs_part, err));
    CHECK(t4x2_validate_layer_hotset(hs_part, err));
    CHECK(hs_part.hot_expert_of[0] == 500);
    CHECK(hs_part.hot_expert_of[1] == 300);
    CHECK(hs_part.hot_expert_of[2] == 100);
    CHECK(hs_part.hot_expert_of[3] == 0); // first unlisted expert in ascending order
    CHECK(hs_part.cold_idx_of[1] == 0);
    CHECK(hs_part.cold_expert_of[0] == 1);

    // Reject duplicate and out-of-range in priority list
    CHECK(!t4x2_build_layer_hotset(8, 4, {3, 3}, hs_part, err));
    CHECK(!t4x2_build_layer_hotset(8, 4, {8}, hs_part, err));
    CHECK(!t4x2_build_layer_hotset(8, 4, {-1}, hs_part, err));
}

static void test_profile_parsing_and_malformed_rejection() {
    const std::vector<int32_t> layer_ne = {8, 0, 8, 8}; // layer 1 is dense
    std::vector<std::vector<int32_t>> prios;
    std::string err;

    // Valid profile with comments, commas, spaces, and missing layer 3 (falls back to identity)
    {
        std::istringstream iss(
            "# Frequency-ranked profile\n"
            "\n"
            "0: 7 5 3 1 6 4 2 0\n"
            "2: 6, 4, 2 # partial list\n"
        );
        CHECK(t4x2_parse_hotset_profile_stream(iss, 4, layer_ne, prios, err));
        CHECK(prios[0].size() == 8 && prios[0][0] == 7 && prios[0][7] == 0);
        CHECK(prios[1].empty());
        CHECK(prios[2].size() == 3 && prios[2][0] == 6 && prios[2][2] == 2);
        CHECK(prios[3].empty()); // missing layer -> caller falls back cleanly to identity

        t4x2_layer_hotset hs3;
        CHECK(t4x2_build_layer_hotset(8, 4, prios[3], hs3, err));
        CHECK(hs3.hot_slot_of[0] == 0 && hs3.hot_slot_of[3] == 3 && hs3.cold_idx_of[4] == 0);
    }

    // Malformed profiles must fail closed
    const char * bad_cases[] = {
        "",                         // empty
        "# only comments\n\n",      // zero entries
        "0 1 2 3\n",                // missing ':'
        "-1: 0 1\n",                // negative layer id
        "4: 0 1\n",                 // layer id >= n_layers
        "abc: 0 1\n",               // non-integer layer id
        "0: 1 2\n0: 3 4\n",         // duplicate layer id
        "1: 0\n",                   // dense layer has no routed experts
        "0:\n",                     // empty expert list
        "0: 0 8\n",                 // expert id >= n_expert
        "0: -1 2\n",                // negative expert id
        "0: 2 3 2\n",               // duplicate expert id
        "0: 1 foo 2\n",             // non-integer expert token
        "0: 1,,2\n",                // empty entry between commas
    };
    for (const char * bad : bad_cases) {
        std::istringstream iss(bad);
        err.clear();
        const bool ok = t4x2_parse_hotset_profile_stream(iss, 4, layer_ne, prios, err);
        CHECK(!ok);
        CHECK(!err.empty());
    }

    // Missing file fails closed
    CHECK(!t4x2_parse_hotset_profile_file("/tmp/nonexistent_t4x2_hotset_profile_xyz.txt", 4, layer_ne, prios, err));
}

// Simulate boot scatter + prefill map_hot / stage_cold / map_cold + host_cb cold lookup
// for a non-identity permutation, verifying exact byte-for-byte expert reconstruction.
static void test_boot_prefill_and_host_cb_simulation() {
    const int32_t n_expert = 16;
    const int32_t n_hot    = 6;
    const int32_t n_stage  = 4;
    const int32_t n_slots  = n_hot + n_stage;
    const size_t  shard    = 16; // bytes per expert shard

    // Non-identity permutation: high IDs pinned hot, low IDs cold.
    std::vector<int32_t> prio = {15, 13, 11, 9, 7, 5, 0, 2, 4, 6, 8, 10, 12, 14, 1, 3};
    t4x2_layer_hotset hs;
    std::string err;
    CHECK(t4x2_build_layer_hotset(n_expert, n_hot, prio, hs, err));

    // Ground-truth expert payloads: byte[j] = (e * 17 + j) & 0xFF
    std::vector<uint8_t> vram_bank((size_t) n_slots * shard, 0);
    std::vector<uint8_t> cold_shard((size_t) hs.n_cold * shard, 0);
    for (int32_t e = 0; e < n_expert; ++e) {
        uint8_t payload[shard];
        for (size_t j = 0; j < shard; ++j) payload[j] = (uint8_t) ((e * 17 + (int32_t) j) & 0xFF);
        if (hs.hot_slot_of[e] >= 0) {
            std::memcpy(vram_bank.data() + (size_t) hs.hot_slot_of[e] * shard, payload, shard);
        } else {
            CHECK(hs.cold_idx_of[e] >= 0);
            std::memcpy(cold_shard.data() + (size_t) hs.cold_idx_of[e] * shard, payload, shard);
        }
    }

    // Init map[e] = hot_slot_of[e]; simulate a prior decode staging cold expert 0 into slot n_hot.
    std::vector<int32_t> map = hs.hot_slot_of;
    map[0] = n_hot; // cold expert 0 (< n_hot!) was dynamically staged

    // Simulate t4x2_map_hot_kernel reset: ONLY reset map[e] >= n_hot.
    for (int32_t e = 0; e < n_expert; ++e) {
        if (map[e] >= n_hot) map[e] = -1;
    }
    CHECK(map[0] == -1);           // dynamically staged cold expert 0 reset!
    CHECK(map[15] == 0);           // permuted hot expert 15 (>= n_hot!) preserved!
    CHECK(map[5] == 5);            // permuted hot expert 5 preserved!

    // Prefill selection containing mix of hot and cold experts (including low-ID cold experts)
    const std::vector<int32_t> ids = {0, 15, 3, 13, 1, 8, 5, 14};
    std::vector<int32_t> resolved_count(ids.size(), 0);

    // Pass 0: map_hot
    for (size_t i = 0; i < ids.size(); ++i) {
        const int32_t e = ids[i];
        const int32_t s = (map[e] >= 0 && map[e] < n_hot) ? map[e] : -1;
        if (s >= 0) {
            resolved_count[i]++;
            for (size_t j = 0; j < shard; ++j) {
                CHECK(vram_bank[(size_t) s * shard + j] == (uint8_t) ((e * 17 + (int32_t) j) & 0xFF));
            }
        }
    }

    // Passes 1..K: cold streaming over c_lo in [0, n_cold)
    for (int32_t c_lo = 0; c_lo < hs.n_cold; c_lo += n_stage) {
        const int32_t cnt = std::min<int32_t>(n_stage, hs.n_cold - c_lo);
        // stage_cold presence scan
        std::vector<int32_t> plane1((size_t) cnt, -1);
        for (int32_t k = 0; k < cnt; ++k) {
            const int32_t e = hs.cold_expert_of[c_lo + k];
            bool present = false;
            for (int32_t id : ids) if (id == e) present = true;
            if (present && (map[e] < 0 || map[e] >= n_hot)) {
                plane1[k] = e;
            }
        }
        // host_cb stage_mode == 1 -> copy cold_shard[cold_idx_of[e]] into staging slot n_hot + k
        for (int32_t k = 0; k < cnt; ++k) {
            const int32_t e = plane1[k];
            if (e < 0) continue;
            const int32_t ci = hs.cold_idx_of[e];
            CHECK(ci >= 0);
            std::memcpy(vram_bank.data() + (size_t) (n_hot + k) * shard,
                        cold_shard.data() + (size_t) ci * shard, shard);
        }
        // map_cold
        for (size_t i = 0; i < ids.size(); ++i) {
            const int32_t e = ids[i];
            const int32_t ci = hs.cold_idx_of[e];
            if (ci >= c_lo && ci < c_lo + cnt && (map[e] < 0 || map[e] >= n_hot)) {
                const int32_t s = n_hot + (ci - c_lo);
                resolved_count[i]++;
                for (size_t j = 0; j < shard; ++j) {
                    CHECK(vram_bank[(size_t) s * shard + j] == (uint8_t) ((e * 17 + (int32_t) j) & 0xFF));
                }
            }
        }
    }

    // Every single selected expert must be resolved in EXACTLY one pass!
    for (size_t i = 0; i < ids.size(); ++i) {
        CHECK(resolved_count[i] == 1);
    }
}

static std::vector<int32_t> reference_dedup(const int32_t * miss_ids, int32_t n_ids, int32_t n_expert) {
    std::vector<int32_t> uniq;
    for (int32_t i = 0; i < n_ids; ++i) {
        const int32_t e = miss_ids[i];
        if (e >= 0 && e < n_expert && std::find(uniq.begin(), uniq.end(), e) == uniq.end()) {
            uniq.push_back(e);
        }
    }
    return uniq;
}

static void test_host_cb_dedup_correctness_zero_alloc_and_benchmark() {
    const int32_t n_expert = 512;
    t4x2_host_cb_dedup d;
    d.init(n_expert);

    // 1. Exact order parity across randomized batches + edge cases + uint32 wraparound
    std::mt19937 rng(42);
    std::uniform_int_distribution<int32_t> dist(-3, n_expert + 2);

    // Force epoch near UINT32_MAX to exercise wraparound reset path
    d.epoch = std::numeric_limits<uint32_t>::max() - 3u;
    for (int iter = 0; iter < 500; ++iter) {
        const int32_t n_ids = (iter % 10 == 0) ? 0 : (1 + (iter * 13) % 128);
        std::vector<int32_t> ids((size_t) n_ids);
        for (int32_t i = 0; i < n_ids; ++i) ids[i] = dist(rng);

        const std::vector<int32_t> want = reference_dedup(ids.data(), n_ids, n_expert);
        const size_t got_n = d.dedup(ids.data(), n_ids, n_expert);
        CHECK(got_n == want.size());
        for (size_t k = 0; k < got_n; ++k) {
            CHECK(d.uniq_buf[k] == want[k]);
        }
    }

    // 2. Prove ZERO heap allocations per call in steady state (10,000 calls)
    std::vector<int32_t> sample(64);
    for (int i = 0; i < 64; ++i) sample[i] = (i * 19) % n_expert;

    // Sanity check: confirm our allocation tracker detects reference_dedup allocations
    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);
    volatile size_t ref_sink = reference_dedup(sample.data(), (int32_t) sample.size(), n_expert).size();
    g_track_allocs.store(false, std::memory_order_relaxed);
    CHECK(ref_sink > 0);
    CHECK(g_alloc_count.load(std::memory_order_relaxed) > 0);

    // Now measure t4x2_host_cb_dedup: MUST be strictly 0 allocations
    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);
    size_t sink = 0;
    for (int iter = 0; iter < 10000; ++iter) {
        sink += d.dedup(sample.data(), (int32_t) sample.size(), n_expert);
    }
    g_track_allocs.store(false, std::memory_order_relaxed);
    const uint64_t new_allocs = g_alloc_count.load(std::memory_order_relaxed);
    CHECK(sink == 10000ull * sample.size());
    CHECK(new_allocs == 0);

    // 3. Microbenchmark: confirm O(n_ids) scaling and speedup vs std::vector + std::find
    const int32_t sizes[] = {16, 64, 256, 1024};
    double ns_per_id_prev = 0.0;
    for (int32_t sz : sizes) {
        std::vector<int32_t> inp((size_t) sz);
        for (int32_t i = 0; i < sz; ++i) inp[i] = i % n_expert;
        const int iters = 2000;

        const auto t0 = std::chrono::steady_clock::now();
        size_t s_new = 0;
        for (int it = 0; it < iters; ++it) {
            s_new += d.dedup(inp.data(), sz, n_expert);
        }
        const auto t1 = std::chrono::steady_clock::now();
        size_t s_old = 0;
        for (int it = 0; it < iters; ++it) {
            s_old += reference_dedup(inp.data(), sz, n_expert).size();
        }
        const auto t2 = std::chrono::steady_clock::now();
        CHECK(s_new == s_old);

        const double new_ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / iters;
        const double old_ns = std::chrono::duration<double, std::nano>(t2 - t1).count() / iters;
        const double ns_per_id = new_ns / (double) sz;
        std::printf("host_cb_dedup bench n_ids=%4d: zero_alloc=%.1f ns (%.2f ns/id) vs old_vec_find=%.1f ns (%.2fx)\n",
                    sz, new_ns, ns_per_id, old_ns, old_ns / std::max(1.0, new_ns));
        // O(n_ids) sanity check: ns/id at 1024 must not blow up quadratically vs 64
        if (sz == 64) {
            ns_per_id_prev = ns_per_id;
        } else if (sz == 1024 && ns_per_id_prev > 0.0) {
            CHECK(ns_per_id < ns_per_id_prev * 4.0 + 5.0);
        }
    }
}

int main() {
    test_identity_and_edge_cases();
    test_non_identity_permutation_and_partial_list();
    test_profile_parsing_and_malformed_rejection();
    test_boot_prefill_and_host_cb_simulation();
    test_host_cb_dedup_correctness_zero_alloc_and_benchmark();
    std::printf("test_hotset_permutation: ALL PASSED\n");
    return 0;
}
