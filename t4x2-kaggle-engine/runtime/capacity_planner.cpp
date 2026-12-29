#include "capacity_planner.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace t4x2 {

namespace {
int64_t guard_for_cap(int64_t cap_vram_mib) {
    if (cap_vram_mib == 0) {
        return kFullGuardMibPerGpu;
    }
    if (cap_vram_mib < 19200 || cap_vram_mib > 27200) {
        throw std::invalid_argument("invalid --cap-vram-mib");
    }
    if (cap_vram_mib == kCap20000Mib) {
        return kCap20000GuardMibPerGpu;
    }
    const int64_t half = (cap_vram_mib + 1) / 2;
    return std::min<int64_t>(kFullGuardMibPerGpu, half);
}
} // namespace

void CapacityPlanner::validate_spill_set(const ArchDescriptor & desc, const CellPlan & plan) {
    // 1) Every tensor marked spillable MUST be a routed expert tensor.
    for (const TensorSpec & t : desc.tensors) {
        if (t.spillable) {
            if (!(t.routed_expert && t.residency == ResidencyClass::ColdExpertStreamable)) {
                throw std::runtime_error("spill_set_violation: non-routed tensor in cold pool: " + t.name);
            }
        }
        if (t.residency == ResidencyClass::HostResidentEmbedding) {
            if (t.spillable || t.routed_expert) {
                throw std::runtime_error("spill_set_violation: token_embd must be row-lookup only: " + t.name);
            }
            if (!t.row_lookup_only) {
                throw std::runtime_error("spill_set_violation: host embedding must declare row_lookup_only: " + t.name);
            }
        }
    }

    // 2) Any spilled bytes must belong exclusively to routed expert tensors.
    if (plan.spilled_routed_gib > 1e-9) {
        bool found_routed = false;
        for (const std::string & name : plan.cold_pool_tensors) {
            if (name.empty()) {
                throw std::runtime_error("spill_set_violation: empty cold-pool tensor name");
            }
            bool matched = false;
            for (const TensorSpec & t : desc.tensors) {
                if (t.name == name) {
                    matched = true;
                    if (!(t.routed_expert && t.residency == ResidencyClass::ColdExpertStreamable && t.spillable)) {
                        throw std::runtime_error("spill_set_violation: non-routed tensor spilled: " + name);
                    }
                    break;
                }
            }
            if (!matched) {
                throw std::runtime_error("spill_set_violation: unknown cold-pool tensor: " + name);
            }
            found_routed = true;
        }
        if (!found_routed) {
            throw std::runtime_error("spill_set_violation: spilled bytes without routed expert tensors");
        }
    }
}

CellPlan CapacityPlanner::plan(const ArchDescriptor & desc, const CapacityConfig & cfg) {
    desc.validate_or_throw();

    if (cfg.ring_mib < kRingMinMib || cfg.ring_mib > kRingHardMaxMib) {
        throw std::invalid_argument("ring_mib out of range (must be in [" +
                                    std::to_string(kRingMinMib) + ", " +
                                    std::to_string(kRingHardMaxMib) + "] MiB)");
    }

    CellPlan p;
    p.cap_mode = cfg.cap_vram_mib != 0;
    p.guard_mib_per_gpu = guard_for_cap(cfg.cap_vram_mib);
    p.ring_mib = cfg.ring_mib;

    const double guard_total_gib = (static_cast<double>(p.guard_mib_per_gpu) * 2.0) / 1024.0;
    p.fixed_vram_gib = desc.memory.runtime_fixed_gib; // 1.50 GiB total (0.75/GPU)
    p.trunk_sharded_gib = desc.memory.trunk_sharded_gib;
    p.trunk_mirrored_per_gpu_gib = desc.memory.trunk_mirrored_per_gpu_gib;
    p.trunk_vram_gib = p.trunk_sharded_gib + 2.0 * p.trunk_mirrored_per_gpu_gib;
    p.routed_experts_gib = desc.memory.routed_experts_gib;
    p.token_embedding_host_gib = desc.memory.token_embedding_host_gib;

    const double cap_reserve = p.cap_mode ? desc.memory.cap_budget_reserve_gib : 0.0;
    const double available_for_routed =
        std::max(0.0, guard_total_gib - p.fixed_vram_gib - p.trunk_vram_gib - cap_reserve);

    const int64_t units = desc.memory.routed_offload_units;
    const double unit_gib = p.routed_experts_gib / static_cast<double>(units);
    int64_t resident_units = 0;
    if (unit_gib > 0.0) {
        resident_units = static_cast<int64_t>(std::floor((available_for_routed + 1e-12) / unit_gib));
        resident_units = std::max<int64_t>(0, std::min<int64_t>(units, resident_units));
    }
    p.hot_routed_gib = std::min(p.routed_experts_gib, unit_gib * static_cast<double>(resident_units));
    p.spilled_routed_gib = std::max(0.0, p.routed_experts_gib - p.hot_routed_gib);
    p.total_vram_gib = p.fixed_vram_gib + p.trunk_vram_gib + p.hot_routed_gib;
    p.budget_vram_mib_per_gpu = p.total_vram_gib * 1024.0 / 2.0;
    p.hot_routed_pct = p.routed_experts_gib > 0.0 ? 100.0 * p.hot_routed_gib / p.routed_experts_gib : 0.0;

    // Binding per-GPU guard assert (with small floating tolerance).
    if (p.budget_vram_mib_per_gpu > static_cast<double>(p.guard_mib_per_gpu) + 1e-6) {
        throw std::runtime_error("capacity_plan: per-GPU guard exceeded");
    }

    // Cold pool directory: routed experts only.
    if (p.spilled_routed_gib > 1e-9) {
        for (const TensorSpec & t : desc.tensors) {
            if (t.routed_expert && t.residency == ResidencyClass::ColdExpertStreamable && t.spillable) {
                p.cold_pool_tensors.push_back(t.name);
            }
        }
    }

    // Host RAM envelope: spill + token_embd + ring (1.0-1.5 GiB default range) + runtime (1.5-2.0 GiB).
    p.ring_selected_gib = static_cast<double>(cfg.ring_mib) / 1024.0;
    const double ring_min_gib = static_cast<double>(kRingMinMib) / 1024.0;
    const double ring_max_gib = static_cast<double>(kRingMaxDefaultMib) / 1024.0;
    p.host_ram_selected_gib = p.spilled_routed_gib + p.token_embedding_host_gib + p.ring_selected_gib +
                              desc.memory.runtime_host_min_gib;
    p.host_ram_min_gib = p.spilled_routed_gib + p.token_embedding_host_gib + ring_min_gib +
                         desc.memory.runtime_host_min_gib;
    p.host_ram_max_gib = p.spilled_routed_gib + p.token_embedding_host_gib + ring_max_gib +
                         desc.memory.runtime_host_max_gib;
    if (p.host_ram_max_gib >= kHostCgroupCeilingGib) {
        throw std::runtime_error("capacity_plan: host RAM envelope exceeds 30 GiB cgroup ceiling");
    }
    p.cgroup_headroom_min_gib = kHostCgroupCeilingGib - p.host_ram_max_gib;
    p.cgroup_headroom_max_gib = kHostCgroupCeilingGib - p.host_ram_min_gib;

    validate_spill_set(desc, p);
    return p;
}

} // namespace t4x2
