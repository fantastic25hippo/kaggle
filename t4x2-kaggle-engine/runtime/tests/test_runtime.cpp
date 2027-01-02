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
    check(scanned >= 6, "arch-agnostic grep scanned runtime files");
}

void test_v2_prefill_allreduce_fusion() {
    // Models ggml_backend_meta_graph_compute::get_i_delayed over 28 MoE layers,
    // each with Pass 0 (hot PARTIAL) + 3 cold chunks (intervening stage_cold,
    // host_call, cache_fill, map_cold + cold PARTIAL + ADD) + shared PARTIAL + ADD.
    enum class OpKind { Partial, Add, Staging, Other };
    struct Node {
        OpKind kind;
        int src0 = -1;
        int src1 = -1;
        int uses = 0;
    };

    auto count_allreduces = [](const std::vector<Node> & nodes) -> int {
        auto uses_node = [&](int idx, int target) {
            return nodes[idx].src0 == target || nodes[idx].src1 == target;
        };
        auto get_i_delayed = [&](int i) -> int {
            int cur = i;
            while (true) {
                if (nodes[cur].uses != 1) return cur;
                bool fused = false;
                for (int id = cur + 1; id < (int) nodes.size(); ++id) {
                    if (uses_node(id, cur)) return cur;
                    if (nodes[id].kind == OpKind::Staging) continue;
                    if (nodes[id].kind != OpKind::Partial) continue;
                    const int other = id;
                    if (nodes[other].uses != 1 || other + 1 >= (int) nodes.size()) return cur;
                    int sum_idx = other + 1;
                    while (sum_idx < (int) nodes.size() &&
                           nodes[sum_idx].kind == OpKind::Staging &&
                           !uses_node(sum_idx, cur) && !uses_node(sum_idx, other)) {
                        sum_idx++;
                    }
                    if (sum_idx >= (int) nodes.size()) return cur;
                    const Node & sum = nodes[sum_idx];
                    if (sum.kind != OpKind::Add ||
                        !((sum.src0 == cur && sum.src1 == other) ||
                          (sum.src0 == other && sum.src1 == cur))) {
                        return cur;
                    }
                    cur = sum_idx;
                    fused = true;
                    break;
                }
                if (!fused) return cur;
            }
        };
        int ar_count = 0;
        for (int i = 0; i < (int) nodes.size(); ++i) {
            if (nodes[i].kind == OpKind::Partial) {
                const int delayed = get_i_delayed(i);
                ar_count++;
                i = delayed;
            }
        }
        return ar_count;
    };

    std::vector<Node> graph;
    auto add_node = [&](OpKind k, int s0 = -1, int s1 = -1) -> int {
        const int idx = (int) graph.size();
        graph.push_back({k, s0, s1, 0});
        if (s0 >= 0) graph[s0].uses++;
        if (s1 >= 0) graph[s1].uses++;
        return idx;
    };

    constexpr int kMoeLayers = 28;
    for (int il = 0; il < kMoeLayers; ++il) {
        add_node(OpKind::Staging); // map_hot
        add_node(OpKind::Staging); // chunk 0 stage_cold + host_call + fill
        int out = add_node(OpKind::Partial); // Pass 0 hot
        for (int c = 0; c < 3; ++c) {
            if (c > 0) {
                add_node(OpKind::Staging); // stage_cold
                add_node(OpKind::Staging); // host_call
                add_node(OpKind::Staging); // cache_fill
            }
            add_node(OpKind::Staging); // map_cold
            int part = add_node(OpKind::Partial);
            out = add_node(OpKind::Add, out, part);
        }
        int shared = add_node(OpKind::Partial);
        out = add_node(OpKind::Add, out, shared);
        add_node(OpKind::Other, out); // residual add outside MoE
    }

    const int ars = count_allreduces(graph);
    check(ars == kMoeLayers, "prefill AllReduce fusion collapses 28 MoE layers to exactly 28 AllReduces");
}

void test_v2_permuted_hotset_and_reseed() {
    constexpr int n_expert = 16;
    constexpr int n_hot = 6;
    constexpr int n_cold = n_expert - n_hot;
    constexpr size_t rows = 4;
    constexpr size_t row_full = 8; // split 4+4 for axis 0, 2+2 rows for axis 1
    constexpr size_t exp_bytes = rows * row_full;

    // Ground-truth expert payloads (distinct per expert & byte).
    std::vector<std::vector<uint8_t>> truth(n_expert, std::vector<uint8_t>(exp_bytes));
    for (int e = 0; e < n_expert; ++e) {
        for (size_t b = 0; b < exp_bytes; ++b) {
            truth[e][b] = static_cast<uint8_t>((e * 31 + b * 7 + 3) & 0xFF);
        }
    }

    // Non-identity initial permutation: hot experts include IDs >= n_hot, cold include IDs < n_hot.
    const std::vector<int> init_order = {15, 11, 2, 9, 14, 0, 1, 3, 4, 5, 6, 7, 8, 10, 12, 13};
    std::vector<int> hot_slot(n_expert, -1);
    std::vector<int> cold_index(n_expert, -1);
    std::vector<int> cold_experts(n_cold, -1);
    for (int s = 0; s < n_hot; ++s) hot_slot[init_order[s]] = s;
    for (int c = 0; c < n_cold; ++c) {
        cold_index[init_order[n_hot + c]] = c;
        cold_experts[c] = init_order[n_hot + c];
    }

    for (int axis : {0, 1}) {
        const size_t shard_bytes = exp_bytes / 2;
        std::vector<uint8_t> vram_bank(n_hot * exp_bytes, 0);
        std::vector<uint8_t> cold_s0(n_cold * shard_bytes, 0);
        std::vector<uint8_t> cold_s1(n_cold * shard_bytes, 0);

        auto scatter_cold = [&](int ci, const uint8_t * src) {
            uint8_t * d0 = cold_s0.data() + (size_t) ci * shard_bytes;
            uint8_t * d1 = cold_s1.data() + (size_t) ci * shard_bytes;
            if (axis == 1) {
                std::memcpy(d0, src, shard_bytes);
                std::memcpy(d1, src + shard_bytes, shard_bytes);
            } else {
                for (size_t r = 0; r < rows; ++r) {
                    std::memcpy(d0 + r * (row_full / 2), src + r * row_full, row_full / 2);
                    std::memcpy(d1 + r * (row_full / 2), src + r * row_full + (row_full / 2), row_full / 2);
                }
            }
        };
        auto gather_cold = [&](int ci, uint8_t * dst) {
            const uint8_t * s0 = cold_s0.data() + (size_t) ci * shard_bytes;
            const uint8_t * s1 = cold_s1.data() + (size_t) ci * shard_bytes;
            if (axis == 1) {
                std::memcpy(dst, s0, shard_bytes);
                std::memcpy(dst + shard_bytes, s1, shard_bytes);
            } else {
                for (size_t r = 0; r < rows; ++r) {
                    std::memcpy(dst + r * row_full, s0 + r * (row_full / 2), row_full / 2);
                    std::memcpy(dst + r * row_full + (row_full / 2), s1 + r * (row_full / 2), row_full / 2);
                }
            }
        };

        // Initial boot placement.
        std::vector<int> hs = hot_slot;
        std::vector<int> ci = cold_index;
        std::vector<int> ce = cold_experts;
        for (int e = 0; e < n_expert; ++e) {
            if (hs[e] >= 0) {
                std::memcpy(vram_bank.data() + (size_t) hs[e] * exp_bytes, truth[e].data(), exp_bytes);
            } else {
                scatter_cold(ci[e], truth[e].data());
            }
        }

        // Simulate prefill router histogram shifting traffic to cold experts {1, 3, 12, 13}.
        std::vector<uint64_t> freq(n_expert, 1);
        freq[1] = 100; freq[3] = 90; freq[12] = 80; freq[13] = 70; freq[15] = 60; freq[0] = 50;
        std::vector<int> ranked(n_expert);
        for (int e = 0; e < n_expert; ++e) ranked[e] = e;
        std::stable_sort(ranked.begin(), ranked.end(), [&](int a, int b) {
            return freq[a] != freq[b] ? freq[a] > freq[b] : a < b;
        });
        std::vector<uint8_t> want_hot(n_expert, 0);
        for (int i = 0; i < n_hot; ++i) want_hot[ranked[i]] = 1;
        std::vector<int> promote, demote;
        for (int e = 0; e < n_expert; ++e) {
            if (want_hot[e] && hs[e] < 0) promote.push_back(e);
            if (!want_hot[e] && hs[e] >= 0) demote.push_back(e);
        }
        check(promote.size() == 4 && demote.size() == 4, "reseed identifies 4 exact hot/cold swaps");

        // In-place VRAM <-> DDR4 swap (zero extra DDR4 slots, zero GGUF reads).
        std::vector<uint8_t> tmp_out(exp_bytes), tmp_in(exp_bytes);
        for (size_t k = 0; k < promote.size(); ++k) {
            const int e_in = promote[k];
            const int e_out = demote[k];
            const int s = hs[e_out];
            const int c = ci[e_in];
            std::memcpy(tmp_out.data(), vram_bank.data() + (size_t) s * exp_bytes, exp_bytes);
            gather_cold(c, tmp_in.data());
            std::memcpy(vram_bank.data() + (size_t) s * exp_bytes, tmp_in.data(), exp_bytes);
            scatter_cold(c, tmp_out.data());
            hs[e_in] = s; ci[e_in] = -1;
            hs[e_out] = -1; ci[e_out] = c; ce[c] = e_out;
        }

        // Verify bijection + bit-exact payload preservation for EVERY expert.
        for (int e = 0; e < n_expert; ++e) {
            check((hs[e] >= 0) != (ci[e] >= 0), "expert is strictly hot or cold");
            std::vector<uint8_t> got(exp_bytes, 0);
            if (hs[e] >= 0) {
                std::memcpy(got.data(), vram_bank.data() + (size_t) hs[e] * exp_bytes, exp_bytes);
            } else {
                check(ce[ci[e]] == e, "cold_experts inverse matches cold_index");
                gather_cold(ci[e], got.data());
            }
            check(got == truth[e], "bit-exact expert payload preserved across axis swap");
        }
    }
}

void test_v2_double_buffered_ring_layout() {
    const size_t ring_bytes = (size_t) kRingDefaultMib * 1024ull * 1024ull; // 256 MiB
    const size_t half_ring = ring_bytes / 2;                                // 128 MiB / GPU
    const size_t buf_stride = half_ring / 2;                                // 64 MiB / double-buffer half
    constexpr size_t max_roles = 3;
    const size_t role_cap = (buf_stride / max_roles) & ~(size_t) 255;

    check(ring_bytes == 256ull * 1024 * 1024, "default ring is 256 MiB");
    check(buf_stride == 64ull * 1024 * 1024, "double-buffer half is 64 MiB/GPU");
    check(role_cap * max_roles <= buf_stride, "per-role windows fit inside buf_stride");

    // Verify disjointness across both devices (0, 1) and consecutive layers (il, il+1).
    for (int dev = 0; dev < 2; ++dev) {
        const size_t base0 = (size_t) dev * half_ring + 0 * buf_stride;
        const size_t base1 = (size_t) dev * half_ring + 1 * buf_stride;
        check(base0 + role_cap * max_roles <= base1, "even and odd layer ring halves are disjoint");
        check(base1 + role_cap * max_roles <= (size_t) (dev + 1) * half_ring, "odd layer ring half stays in device half");
    }
}

} // namespace

int main() {
    test_capacity_plans();
    test_spill_set_rejection();
    test_hardware_config_header();
    test_transport();
    test_arch_agnostic_sources();
    test_v2_prefill_allreduce_fusion();
    test_v2_permuted_hotset_and_reseed();
    test_v2_double_buffered_ring_layout();
    if (failures != 0) {
        std::cerr << failures << " runtime test failure(s)\n";
        return 1;
    }
    std::cout << "test_runtime: PASS\n";
    return 0;
}
