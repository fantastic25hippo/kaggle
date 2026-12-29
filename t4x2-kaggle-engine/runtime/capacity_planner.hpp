#pragma once

#include "../models/arch_descriptor.hpp"
#include "t4x2_hardware_config.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace t4x2 {

// Hardware guards come from the CMake-generated header (single source:
// configs/hardware/t4x2.json). Full guard = 14911 - 1024 = 13887 MiB/GPU.
constexpr int64_t kFullGuardMibPerGpu = hw::kFullGuardMibPerGpu;
constexpr int64_t kCap20000GuardMibPerGpu = hw::kCap20000GuardMibPerGpu; // 18.75 GiB total for 20,000 MiB cap
constexpr int64_t kCap20000Mib = 20000;
constexpr int64_t kRingMinMib = hw::kRingMinMib;
constexpr int64_t kRingDefaultMib = 256;
constexpr int64_t kRingMaxDefaultMib = 1536;
constexpr int64_t kRingHardMaxMib = hw::kPinnedHardCapMib;
constexpr double kHostCgroupCeilingGib =
    static_cast<double>(hw::kHostRamCeilingMib) / 1024.0;

struct CapacityConfig {
    int64_t cap_vram_mib = 0; // 0 => full, 20000 => 20,000 MiB cap tier
    int64_t ring_mib = kRingDefaultMib;
};

struct CellPlan {
    bool    cap_mode = false;
    int64_t guard_mib_per_gpu = kFullGuardMibPerGpu;

    double fixed_vram_gib = 0.0; // runtime/KV/state/scratch
    double trunk_sharded_gib = 0.0;
    double trunk_mirrored_per_gpu_gib = 0.0;
    double trunk_vram_gib = 0.0; // sharded + 2 * mirrored (TP duplication accounted)
    double routed_experts_gib = 0.0;
    double hot_routed_gib = 0.0;
    double spilled_routed_gib = 0.0;
    double total_vram_gib = 0.0;
    double budget_vram_mib_per_gpu = 0.0;
    double hot_routed_pct = 0.0;

    int64_t ring_mib = kRingDefaultMib;
    double  ring_selected_gib = 0.0;
    double  token_embedding_host_gib = 0.0;
    double  host_ram_selected_gib = 0.0;
    double  host_ram_min_gib = 0.0;
    double  host_ram_max_gib = 0.0;
    double  cgroup_headroom_min_gib = 0.0;
    double  cgroup_headroom_max_gib = 0.0;

    std::vector<std::string> cold_pool_tensors; // routed experts ONLY
};

class CapacityPlanner {
public:
    static CellPlan plan(const ArchDescriptor & desc, const CapacityConfig & cfg);

    // Hard invariant: cold_pool subset-of routed_experts ONLY; token_embd row lookup only.
    static void validate_spill_set(const ArchDescriptor & desc, const CellPlan & plan);
};

} // namespace t4x2
