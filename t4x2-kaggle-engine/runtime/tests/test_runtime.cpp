#include "capacity_planner.hpp"
#include "t4x2_hardware_config.hpp"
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
    check(cf.guard_mib_per_gpu == kFullGuardMibPerGpu, "chunked full guard 13887");
    check(near(cf.fixed_vram_gib + cf.trunk_vram_gib, 4.99, 0.01), "chunked fixed 4.99");
    check(near(cf.hot_routed_gib, 22.13, 0.02), "chunked full hot 22.13");
    check(near(cf.spilled_routed_gib, 5.73, 0.02), "chunked full spill 5.73");
    check(near(cf.total_vram_gib, 27.12, 0.02), "chunked full total 27.12");
    check(cf.budget_vram_mib_per_gpu <= kFullGuardMibPerGpu + 1e-6, "chunked full budget <= guard");
    check(near(cf.host_ram_min_gib, 8.85, 0.02), "chunked full host min 8.85");
    check(near(cf.host_ram_max_gib, 10.73, 0.02), "chunked full host max 10.73");
    check(near(cf.cgroup_headroom_min_gib, 19.27, 0.02), "chunked full headroom min 19.27");
    check(near(cf.cgroup_headroom_max_gib, 21.15, 0.02), "chunked full headroom max 21.15");
    check(!cf.cold_pool_tensors.empty(), "chunked full has routed cold pool");

    const CellPlan cc = CapacityPlanner::plan(chunked, cap);
    check(cc.guard_mib_per_gpu == kCap20000GuardMibPerGpu, "chunked cap guard 9600");
    check(near(cc.hot_routed_gib, 13.76, 0.02), "chunked cap hot 13.76");
    check(near(cc.spilled_routed_gib, 14.10, 0.02), "chunked cap spill 14.10");
    check(near(cc.total_vram_gib, 18.75, 0.02), "chunked cap total 18.75");
    check(cc.budget_vram_mib_per_gpu <= kCap20000GuardMibPerGpu + 1e-6, "chunked cap budget <= guard");
    check(near(cc.host_ram_min_gib, 17.23, 0.02), "chunked cap host min 17.23");
    check(near(cc.host_ram_max_gib, 19.10, 0.02), "chunked cap host max 19.10");
    check(near(cc.cgroup_headroom_min_gib, 10.90, 0.02), "chunked cap headroom min 10.90");
    check(near(cc.cgroup_headroom_max_gib, 12.77, 0.02), "chunked cap headroom max 12.77");

    const CellPlan df = CapacityPlanner::plan(delta, full);
    check(df.guard_mib_per_gpu == kFullGuardMibPerGpu, "delta full guard 13887");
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
    check(near(dc.host_ram_min_gib, 8.97, 0.02), "delta cap host min 8.97");
    check(near(dc.host_ram_max_gib, 10.85, 0.02), "delta cap host max 10.85");
    check(near(dc.cgroup_headroom_min_gib, 19.15, 0.02), "delta cap headroom min 19.15");
    check(near(dc.cgroup_headroom_max_gib, 21.03, 0.02), "delta cap headroom max 21.03");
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

    // Ring bounds: >3072 MiB hard reject, <128 MiB reject; 1280 stays valid.
    ArchDescriptor d3 = model_by_expert_count(256);
    CapacityConfig bad_ring = cfg;
    bad_ring.ring_mib = 3073;
    expect_throw([&] { CapacityPlanner::plan(d3, bad_ring); }, "capacity planner rejects ring >3072");
    CapacityConfig bad_ring_low = cfg;
    bad_ring_low.ring_mib = 127;
    expect_throw([&] { CapacityPlanner::plan(d3, bad_ring_low); }, "capacity planner rejects ring <128");
    CapacityConfig legacy_ring = cfg;
    legacy_ring.ring_mib = 1280;
    check(CapacityPlanner::plan(d3, legacy_ring).ring_mib == 1280,
          "ring 1280 MiB CLI compatibility retained");
    check(kRingDefaultMib >= kRingMinMib && kRingDefaultMib <= kRingMaxDefaultMib,
          "default ring in generated 128-1536 MiB envelope");
}

void test_hardware_config_header() {
    // Values come from the CMake-generated t4x2_hardware_config.hpp, parsed
    // out of configs/hardware/t4x2.json at configure time (no C++ JSON here).
    check(hw::kVramPerGpuMib == 14911, "generated kVramPerGpuMib 14911");
    check(hw::kVramSafetyHeadroomMib == 1024, "generated kVramSafetyHeadroomMib 1024");
    check(hw::kFullGuardMibPerGpu == 13887, "generated full guard 13887");
    check(hw::kCap20000GuardMibPerGpu == 9600, "generated cap20 guard 9600");
    check(hw::kRingMinMib == 128, "generated ring min 128");
    check(hw::kPinnedHardCapMib == 3072, "generated pinned hard cap 3072");
    check(hw::kHostRamCeilingMib == 30720, "generated host RAM ceiling 30720");
    check(hw::kHostRamHeadroomMib == 5120, "generated host RAM headroom 5120");
    check(kFullGuardMibPerGpu == 13887 && kCap20000GuardMibPerGpu == 9600 &&
              kRingMinMib == 128 && kRingHardMaxMib == 3072,
          "planner aliases match generated header");
    check(kRingDefaultMib == 256, "planner default bounce ring 256 MiB");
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
    check(!decode.grouped_dp4a_prefill && !decode.bf16_tc_allowed && !decode.bf16_allreduce_allowed,
          "hard bans preserved");

    const TransportPlan prefill = TransportSelector::select(p, true);
    check(prefill.regime == TransportRegime::REGIME_B_PREFILL_TC, "P2P prefill selects Regime B");
    check(!prefill.grouped_dp4a_prefill && !prefill.bf16_tc_allowed && !prefill.bf16_allreduce_allowed,
          "prefill hard bans preserved");

    BootProbeCaps p_off = p;
    p_off.p2p_matrix = false;
    const TransportPlan c = TransportSelector::select(p_off, false);
    check(c.regime == TransportRegime::REGIME_C_SHM_SAFE_PP2, "P2P off selects Regime C");
    check(!c.use_p2p && c.use_shm_safe, "Regime C SHM-safe");
    check(c.tp_degree == 1 && c.pp_degree == 2, "Regime C coarse 2-stage PP");
    check(c.fallback_floor_fraction_of_regime_a == 0.5, "Regime C >=50% Regime A floor");
    check(c.max_handoff_ms <= 27.18 + 1e-9, "Regime C handoff bound");
    check(!c.bf16_tc_allowed && !c.bf16_allreduce_allowed, "Regime C bans BF16 TC and collectives");

    const TransportPlan c_prefill = TransportSelector::select(p_off, true);
    check(c_prefill.regime == TransportRegime::REGIME_B_PREFILL_TC && c_prefill.use_shm_safe && !c_prefill.use_p2p,
          "P2P off prefill preserves SHM-safe fallback");
    check(!c_prefill.bf16_tc_allowed && !c_prefill.bf16_allreduce_allowed,
          "P2P off prefill bans BF16 collectives");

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
    check(scanned >= 6, "arch-agnostic grep scanned runtime files");
}

} // namespace

int main() {
    test_capacity_plans();
    test_spill_set_rejection();
    test_hardware_config_header();
    test_transport();
    test_arch_agnostic_sources();
    if (failures != 0) {
        std::cerr << failures << " runtime test failure(s)\n";
        return 1;
    }
    std::cout << "test_runtime: PASS\n";
    return 0;
}
