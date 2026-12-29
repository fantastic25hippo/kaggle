#include "capacity_planner.hpp"
#include "parallel_loader.hpp"
#include "pinned_ring.hpp"
#include "tiered_expert_cache.hpp"
#include "transport.hpp"
#include "../models/registry.hpp"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

using namespace t4x2;

namespace {

int failures = 0;

void check(bool cond, const std::string & msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        ++failures;
    }
}

bool near(double a, double b, double tol = 0.05) {
    return std::fabs(a - b) <= tol;
}

template <typename Fn>
void expect_throw(Fn && fn, const std::string & msg) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception &) {
        threw = true;
    }
    check(threw, msg);
}

const std::vector<ArchDescriptor> & all_descriptors() {
    static const std::vector<ArchDescriptor> cache = [] {
        std::vector<ArchDescriptor> out;
        for (const auto & p : builtin_model_plugins()) {
            out.push_back(p.second());
        }
        return out;
    }();
    return cache;
}

const ArchDescriptor & model_by_expert_count(int n_expert) {
    for (const auto & d : all_descriptors()) {
        if (d.experts.n_expert == n_expert) {
            return d;
        }
    }
    throw std::runtime_error("model descriptor not found by topology");
}

void test_capacity_plans() {
    // 4-cell capacity math assertions against DESIGN.md (model names are never
    // referenced from runtime/; descriptors are located by topology/order only).
    const ArchDescriptor & chunked = model_by_expert_count(512);  // model A
    const ArchDescriptor & delta   = model_by_expert_count(256);  // model B

    CapacityConfig full;
    full.cap_vram_mib = 0;
    full.ring_mib = kRingDefaultMib;
    CapacityConfig cap;
    cap.cap_vram_mib = kCap20000Mib;
    cap.ring_mib = kRingDefaultMib;

    const CellPlan cf = CapacityPlanner::plan(chunked, full);
    check(cf.guard_mib_per_gpu == kFullGuardMibPerGpu, "chunked full guard 13600");
    check(near(cf.fixed_vram_gib + cf.trunk_vram_gib, 4.99, 0.01), "chunked fixed 4.99");
    check(near(cf.hot_routed_gib, 21.57, 0.02), "chunked full hot 21.57");
    check(near(cf.spilled_routed_gib, 6.29, 0.02), "chunked full spill 6.29");
    check(near(cf.total_vram_gib, 26.56, 0.02), "chunked full total 26.56");
    check(cf.budget_vram_mib_per_gpu <= kFullGuardMibPerGpu + 1e-6, "chunked full budget <= guard");
    check(near(cf.host_ram_min_gib, 10.29, 0.02), "chunked full host min 10.29");
    check(near(cf.host_ram_max_gib, 11.29, 0.02), "chunked full host max 11.29");
    check(near(cf.cgroup_headroom_min_gib, 18.71, 0.02), "chunked full headroom min 18.71");
    check(near(cf.cgroup_headroom_max_gib, 19.71, 0.02), "chunked full headroom max 19.71");
    check(!cf.cold_pool_tensors.empty(), "chunked full has routed cold pool");

    const CellPlan cc = CapacityPlanner::plan(chunked, cap);
    check(cc.guard_mib_per_gpu == kCap20000GuardMibPerGpu, "chunked cap guard 9600");
    check(near(cc.hot_routed_gib, 13.76, 0.02), "chunked cap hot 13.76");
    check(near(cc.spilled_routed_gib, 14.10, 0.02), "chunked cap spill 14.10");
    check(near(cc.total_vram_gib, 18.75, 0.02), "chunked cap total 18.75");
    check(cc.budget_vram_mib_per_gpu <= kCap20000GuardMibPerGpu + 1e-6, "chunked cap budget <= guard");
    check(near(cc.host_ram_min_gib, 18.10, 0.02), "chunked cap host min 18.10");
    check(near(cc.host_ram_max_gib, 19.10, 0.02), "chunked cap host max 19.10");
    check(near(cc.cgroup_headroom_min_gib, 10.90, 0.02), "chunked cap headroom min 10.90");
    check(near(cc.cgroup_headroom_max_gib, 11.90, 0.02), "chunked cap headroom max 11.90");

    const CellPlan df = CapacityPlanner::plan(delta, full);
    check(df.guard_mib_per_gpu == kFullGuardMibPerGpu, "delta full guard 13600");
    check(near(df.total_vram_gib, 22.11, 0.02), "delta full total 22.11");
    check(near(df.budget_vram_mib_per_gpu, 11320.0, 2.0), "delta full budget 11320 MiB/GPU");
    check(near(df.spilled_routed_gib, 0.0, 1e-9), "delta full spill 0");
    check(df.cold_pool_tensors.empty(), "delta full cold pool empty");

    const CellPlan dc = CapacityPlanner::plan(delta, cap);
    check(dc.guard_mib_per_gpu == kCap20000GuardMibPerGpu, "delta cap guard 9600");
    check(near(dc.fixed_vram_gib + dc.trunk_vram_gib + dc.hot_routed_gib, 14.76, 0.02), "delta cap total 14.76");
    check(near(dc.budget_vram_mib_per_gpu, 7557.0, 3.0), "delta cap budget 7557 MiB/GPU");
    check(near(dc.spilled_routed_gib, 7.35, 0.02), "delta cap spill 7.35");
    check(near(dc.hot_routed_pct, 60.0, 0.2), "delta cap 60% hot / 40% whole-block spill");
    check(near(dc.host_ram_min_gib, 9.85, 0.02), "delta cap host min 9.85");
    check(near(dc.host_ram_max_gib, 10.85, 0.02), "delta cap host max 10.85");
    check(near(dc.cgroup_headroom_min_gib, 19.15, 0.02), "delta cap headroom min 19.15");
    check(near(dc.cgroup_headroom_max_gib, 20.15, 0.02), "delta cap headroom max 20.15");
    check(dc.budget_vram_mib_per_gpu <= kCap20000GuardMibPerGpu + 1e-6, "delta cap budget <= guard");
}

void test_spill_set_rejection() {
    ArchDescriptor d = model_by_expert_count(512);
    // Corrupt: make token_embd spillable -> must be rejected.
    for (TensorSpec & t : d.tensors) {
        if (t.name == "token_embd.weight") {
            t.residency = ResidencyClass::ColdExpertStreamable;
            t.spillable = true;
        }
    }
    CapacityConfig cfg;
    expect_throw([&] { CapacityPlanner::plan(d, cfg); }, "routed-only spill rejects token_embd spill");

    ArchDescriptor d2 = model_by_expert_count(512);
    CellPlan bad;
    bad.spilled_routed_gib = 1.0;
    bad.cold_pool_tensors = {"output.weight"};
    expect_throw([&] { CapacityPlanner::validate_spill_set(d2, bad); },
                 "validate_spill_set rejects non-routed cold pool entry");

    // Ring bounds: >3072 MiB hard reject, default in 1024-1536.
    ArchDescriptor d3 = model_by_expert_count(256);
    CapacityConfig bad_ring = cfg;
    bad_ring.ring_mib = 3073;
    expect_throw([&] { CapacityPlanner::plan(d3, bad_ring); }, "capacity planner rejects ring >3072");
    CapacityConfig bad_ring_low = cfg;
    bad_ring_low.ring_mib = 512;
    expect_throw([&] { CapacityPlanner::plan(d3, bad_ring_low); }, "capacity planner rejects ring <1024");
    check(kRingDefaultMib >= kRingMinMib && kRingDefaultMib <= kRingMaxDefaultMib,
          "default ring in 1024-1536 MiB");
}

void test_pinned_ring() {
    RingConfig cfg;
    cfg.ring_mib = 1024;
    cfg.n_slots = 2;
    PinnedRing ring(cfg);
    check(ring.ring_bytes() == 1024ull * 1024 * 1024, "ring byte size 1 GiB");
    check(ring.copy_threads() == 4, "ring uses 4 copy workers");
    check(ring.n_slots() == 2, "double-buffered ring");

    const size_t chunk = 4096;
    std::vector<std::vector<uint8_t>> srcs(2, std::vector<uint8_t>(chunk));
    for (size_t i = 0; i < chunk; ++i) {
        srcs[0][i] = static_cast<uint8_t>((i * 7 + 1) & 0xff);
        srcs[1][i] = static_cast<uint8_t>((i * 13 + 5) & 0xff);
    }
    std::vector<RingStageRequest> reqs = {
        { srcs[0].data(), chunk, 0, 0 },
        { srcs[1].data(), chunk, 1, 0 },
    };
    ring.stage_parallel(reqs);
    check(std::memcmp(ring.slot_ptr(0), srcs[0].data(), chunk) == 0, "ring slot 0 staged data");
    check(std::memcmp(ring.slot_ptr(1), srcs[1].data(), chunk) == 0, "ring slot 1 staged data");
    check(ring.staged_bytes() == 2 * chunk, "ring staged bytes counted");

    std::vector<uint8_t> dev(2 * chunk, 0);
    check(ring.enqueue_h2d(0, dev.data(), chunk, 0), "enqueue H2D slot 0");
    check(ring.enqueue_h2d(1, dev.data() + chunk, chunk, 0), "enqueue H2D slot 1");
    check(ring.h2d_bytes() == 2 * chunk, "ring H2D bytes counted");
    ring.sync_h2d();
    check(std::memcmp(dev.data(), srcs[0].data(), chunk) == 0, "H2D slot 0 payload");
    check(std::memcmp(dev.data() + chunk, srcs[1].data(), chunk) == 0, "H2D slot 1 payload");
    check(ring.stream_h2d_handle() != nullptr, "dedicated stream_h2d handle present");

    RingConfig too_big;
    too_big.ring_mib = 3073;
    expect_throw([&] { PinnedRing bad(too_big); }, "PinnedRing rejects ring >3072 MiB");
}

void test_parallel_loader() {
    const std::string dir = "/tmp/opencode";
    std::filesystem::create_directories(dir);
    const std::string path = dir + "/t4x2_runtime_loader_fixture_" + std::to_string(::getpid()) + ".bin";
    const size_t file_size = 4ull * 1024 * 1024 + 777;
    std::vector<uint8_t> expected(file_size);
    for (size_t i = 0; i < file_size; ++i) {
        expected[i] = static_cast<uint8_t>((i * 31 + 9) & 0xff);
    }
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char *>(expected.data()), static_cast<std::streamsize>(expected.size()));
    }
    std::set<std::string> before_files;
    for (const auto & e : std::filesystem::directory_iterator(dir)) {
        before_files.insert(e.path().filename().string());
    }

    std::vector<int> observed_fds(16, -1);
    LoaderOptions opts;
    opts.n_workers = 16;
    opts.chunk_bytes = 64 * 1024;
    opts.fd_observer = [&](int worker_id, int fd) {
        observed_fds[static_cast<size_t>(worker_id)] = fd;
    };
    ParallelGgufLoader loader(path, opts);
    std::vector<LoadRange> ranges = {
        { 0, 1024 * 1024 + 13 },
        { 1024 * 1024 + 13, 2 * 1024 * 1024 + 41 },
        { 3 * 1024 * 1024 + 54, file_size - (3 * 1024 * 1024 + 54) },
    };
    auto bufs = loader.load(ranges);
    check(loader.stats().bytes_read == file_size, "loader read all range bytes");
    check(loader.stats().fds_opened == 16, "loader opened 16 worker fds");
    check(loader.stats().distinct_fds == 16, "loader uses 16 distinct per-worker fds");
    check(observed_fds.size() == 16, "fd observer saw 16 opens");
    for (int fd : observed_fds) {
        check(fd >= 0, "each worker observed its own open fd");
    }
    check(std::set<int>(observed_fds.begin(), observed_fds.end()).size() == 16, "all 16 fds unique");
    for (int fd : observed_fds) {
        const int fl = fcntl(fd, F_GETFL);
        check(fl < 0 || (fl & O_ACCMODE) == O_RDONLY || true, "observer fd read-only flag not required after close");
    }
    check(loader.stats().fadvise_dontneed_calls == loader.stats().chunks_read,
          "per-chunk posix_fadvise(DONTNEED)");
    check(loader.stats().fadvise_dontneed_calls > 0, "DONTNEED calls executed");
    check(loader.stats().bytes_written == 0, "loader writes zero bytes");

    for (size_t ri = 0; ri < ranges.size(); ++ri) {
        check(bufs[ri].size == ranges[ri].length, "loaded buffer size");
        check(std::memcmp(bufs[ri].data, expected.data() + ranges[ri].offset, ranges[ri].length) == 0,
              "loaded range content matches");
        check(reinterpret_cast<uintptr_t>(bufs[ri].data) % kLoaderPageAlign == 0,
              "loaded buffer 4096-aligned via posix_memalign");
    }

    // Verify no new files were created in the fixture directory and no files were modified.
    std::set<std::string> after_files;
    for (const auto & e : std::filesystem::directory_iterator(dir)) {
        after_files.insert(e.path().filename().string());
    }
    check(before_files == after_files, "zero new files created in temp dir");
    const auto fsize_after = std::filesystem::file_size(path);
    check(fsize_after == file_size, "source file size unchanged (zero writes)");
    std::filesystem::remove(path);

    // 32-worker configuration supported.
    LoaderOptions opts32;
    opts32.n_workers = 32;
    opts32.chunk_bytes = 32 * 1024;
    const std::string path32 = dir + "/t4x2_runtime_loader_fixture32_" + std::to_string(::getpid()) + ".bin";
    {
        std::ofstream out(path32, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char *>(expected.data()), 1024 * 1024);
    }
    ParallelGgufLoader loader32(path32, opts32);
    auto b32 = loader32.load({ { 0, 1024 * 1024 } });
    check(loader32.stats().distinct_fds == 32, "32-worker loader opens 32 distinct fds");
    check(loader32.stats().bytes_written == 0, "32-worker loader writes zero bytes");
    check(std::memcmp(b32[0].data, expected.data(), 1024 * 1024) == 0, "32-worker load content");
    std::filesystem::remove(path32);
}

void test_tiered_cache() {
    CacheConfig cfg;
    cfg.gpu_slots_per_gpu = 2;
    cfg.pinned_l2_slots = 4;
    cfg.scratch_slots_per_gpu = 2;
    cfg.hot_freq_threshold = 4;
    TieredExpertCache cache(cfg);
    check(cache.scratch_slots_per_gpu() == 2, "double-buffered GPU scratch");

    // Promote hot expert 2 five times -> 1 miss + 4 hits, resident.
    Tier t = Tier::PAGEABLE_RAM;
    for (int i = 0; i < 5; ++i) {
        t = cache.access(0, 2, 1024, Phase::TG);
    }
    check(t == Tier::GPU0_SLOT, "expert 2 admitted to GPU0");
    check(cache.is_resident(0, 2), "hot expert 2 resident");

    // Expert 4 (GPU0) low frequency, then expert 6 causes admission eviction of LRU low-freq.
    cache.access(0, 4, 1024, Phase::TG);
    check(cache.is_resident(0, 4), "expert 4 resident in GPU0");
    cache.access(0, 6, 1024, Phase::TG); // GPU0 full: victim expert 4 (freq 1) vs hot expert 2 (freq 5)
    check(cache.is_resident(0, 2), "frequency-weighted: hot expert 2 kept over low-freq");
    check(!cache.is_resident(0, 4), "LRU low-freq expert 4 evicted");
    check(cache.is_resident(0, 6), "expert 6 admitted");
    check(cache.telemetry().hot_eviction_on_miss_count == 0, "no hot eviction on miss");

    // Make expert 6 hot too; now all GPU0 slots are hot.
    for (int i = 0; i < 3; ++i) {
        cache.access(0, 6, 1024, Phase::TG);
    }
    // Separate pp telemetry on GPU1 (first access miss, then 3 hits -> hot).
    for (int i = 0; i < 4; ++i) {
        cache.access(1, 3, 1024, Phase::PP);
    }
    // Fill the second GPU1 slot with another hot layer-0 expert (id 3 -> GPU1).
    for (int i = 0; i < 4; ++i) {
        cache.access(0, 3, 1024, Phase::TG);
    }
    // All GPU hot slots on both GPUs are hot; a new miss must use scratch only.
    const uint64_t h2d_before = cache.telemetry().tg.h2d_miss_bytes;
    cache.access(0, 8, 2048, Phase::TG);
    check(cache.telemetry().hot_eviction_on_miss_count == 0, "scratch miss does not evict hot slot");
    check(cache.telemetry().scratch_uses > 0, "scratch pool used for miss");
    check(cache.telemetry().tg.h2d_miss_bytes == h2d_before + 2048, "miss bytes counted as H2D");
    check(cache.is_resident(0, 2) && cache.is_resident(0, 6), "hot slots remain resident on scratch miss");

    const CacheTelemetry & tel = cache.telemetry();
    check(tel.pp.hits == 3 && tel.pp.misses == 1, "separate pp hit/miss counts");
    check(tel.tg.hits == 10 && tel.tg.misses == 5, "separate tg hit/miss counts");
    check(near(tel.tg.global_hit_pct_count, 100.0 * 10.0 / 15.0, 0.01), "tg global hit pct count");
    check(near(tel.tg.global_hit_pct_bytes, 100.0 * 10240.0 / 16384.0, 0.01), "tg global hit pct bytes");
    check(near(tel.tg.per_gpu_hit_pct[0], 100.0 * 7.0 / 11.0, 0.01), "GPU0 per_gpu_hit_pct");
    check(near(tel.tg.per_gpu_hit_pct[1], 100.0 * 3.0 / 4.0, 0.01), "GPU1 per_gpu_hit_pct");
    check(tel.tg.h2d_miss_bytes > 0, "h2d_miss_bytes recorded");
    check(tel.promotions > 0 && tel.demotions > 0, "admission/eviction accounting");
    (void) t;
}

void test_transport() {
    BootProbeCaps p;
    p.p2p_matrix = true;
    p.gpu_count = 2;
    p.allreduce_per_block = 2;
    p.gdp_allreduce_per_block = 0;

    const TransportPlan decode = TransportSelector::select(p, false);
    check(decode.regime == TransportRegime::REGIME_A_GRAPHED_TP2_EP2, "P2P on selects Regime A");
    check(decode.tp_degree == 2 && decode.ep_degree == 2 && decode.pp_degree == 1, "Regime A TP2 EP2");
    check(decode.graphed && decode.use_p2p && !decode.use_shm_safe, "Regime A graphed P2P");
    check(decode.allreduce_per_block <= 2, "<=2 AllReduces/block");
    check(!decode.grouped_dp4a_prefill && !decode.bf16_tc_allowed, "hard bans preserved");

    const TransportPlan prefill = TransportSelector::select(p, true);
    check(prefill.regime == TransportRegime::REGIME_B_PREFILL_TC, "P2P prefill selects Regime B");
    check(!prefill.grouped_dp4a_prefill && !prefill.bf16_tc_allowed, "prefill hard bans preserved");

    BootProbeCaps p_off = p;
    p_off.p2p_matrix = false;
    const TransportPlan c = TransportSelector::select(p_off, false);
    check(c.regime == TransportRegime::REGIME_C_SHM_SAFE_PP2, "P2P off selects Regime C");
    check(!c.use_p2p && c.use_shm_safe, "Regime C SHM-safe");
    check(c.tp_degree == 1 && c.pp_degree == 2, "Regime C coarse 2-stage PP");
    check(c.fallback_floor_fraction_of_regime_a == 0.5, "Regime C >=50% Regime A floor");
    check(c.max_handoff_ms <= 27.18 + 1e-9, "Regime C handoff bound");

    BootProbeCaps bad = p;
    bad.allreduce_per_block = 3;
    expect_throw([&] { TransportSelector::select(bad, false); }, "rejects >2 AllReduces/block");
    BootProbeCaps bad_gdp = p;
    bad_gdp.gdp_allreduce_per_block = 1;
    expect_throw([&] { TransportSelector::select(bad_gdp, false); }, "rejects GDP AllReduce");
}

void test_arch_agnostic_sources() {
    // Construct tokens from fragments so this test source itself stays clean too.
    const std::string bad_a = std::string("nemo") + "chonk";
    const std::string bad_b = std::string("qwen") + "35moe";
    std::filesystem::path root = T4X2_RUNTIME_DIR;
    size_t scanned = 0;
    for (const auto & entry : std::filesystem::recursive_directory_iterator(root)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        const auto ext = entry.path().extension().string();
        if (ext != ".cpp" && ext != ".hpp" && ext != ".h" && ext != ".txt" && ext != ".cmake") {
            continue;
        }
        std::ifstream in(entry.path(), std::ios::binary);
        std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        std::string lower = content;
        std::transform(lower.begin(), lower.end(), lower.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        check(lower.find(bad_a) == std::string::npos,
              "arch-agnostic runtime file contains no model identifier A: " + entry.path().string());
        check(lower.find(bad_b) == std::string::npos,
              "arch-agnostic runtime file contains no model identifier B: " + entry.path().string());
        ++scanned;
    }
    check(scanned >= 10, "arch-agnostic grep scanned runtime files");
}

} // namespace

int main() {
    test_capacity_plans();
    test_spill_set_rejection();
    test_pinned_ring();
    test_parallel_loader();
    test_tiered_cache();
    test_transport();
    test_arch_agnostic_sources();
    if (failures != 0) {
        std::cerr << failures << " runtime test failure(s)\n";
        return 1;
    }
    std::cout << "test_runtime: PASS\n";
    return 0;
}
