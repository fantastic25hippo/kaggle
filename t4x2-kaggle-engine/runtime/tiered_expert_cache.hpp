#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace t4x2 {

enum class Tier {
    GPU0_SLOT,
    GPU1_SLOT,
    PINNED_L2,
    PAGEABLE_RAM,
};

enum class Phase {
    PP,
    TG,
};

struct PhaseTelemetry {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t hit_bytes = 0;
    uint64_t miss_bytes = 0;
    uint64_t gpu_hits[2] = { 0, 0 };
    uint64_t gpu_accesses[2] = { 0, 0 };
    uint64_t gpu_hit_bytes[2] = { 0, 0 };
    uint64_t gpu_access_bytes[2] = { 0, 0 };
    uint64_t h2d_miss_bytes = 0;
    double global_hit_pct_count = 0.0;
    double global_hit_pct_bytes = 0.0;
    double per_gpu_hit_pct[2] = { 0.0, 0.0 };
};

struct CacheTelemetry {
    PhaseTelemetry pp;
    PhaseTelemetry tg;
    uint64_t hot_eviction_on_miss_count = 0;
    uint64_t scratch_uses = 0;
    uint64_t promotions = 0;
    uint64_t demotions = 0;
    uint64_t pageable_cold_reads = 0;
};

struct CacheConfig {
    size_t gpu_slots_per_gpu = 8;
    size_t pinned_l2_slots = 16;
    size_t scratch_slots_per_gpu = 2; // pre-allocated double-buffered GPU scratch
    uint64_t hot_freq_threshold = 4;
};

class TieredExpertCache {
public:
    explicit TieredExpertCache(const CacheConfig & cfg = {});

    // Access ranks expert (layer, expert_id). Returns the effective tier serving the access.
    // Hits are GPU-slot resident; misses stream through the pre-allocated scratch pool and
    // never evict a hot slot (hot_eviction_on_miss_count stays 0).
    Tier access(int layer, int expert_id, size_t expert_bytes, Phase phase);

    Tier tier_of(int layer, int expert_id) const;
    bool is_resident(int layer, int expert_id) const;
    size_t used_gpu_slots(int gpu) const;
    size_t scratch_slots_per_gpu() const { return cfg_.scratch_slots_per_gpu; }
    const CacheTelemetry & telemetry() const { return tel_; }
    const CacheConfig & config() const { return cfg_; }
    void reset_telemetry();

private:
    struct Entry {
        int layer = 0;
        int expert = 0;
        Tier tier = Tier::PAGEABLE_RAM;
        int slot = -1;
        uint64_t freq = 0;
        uint64_t last_tick = 0;
        size_t bytes = 0;
    };

    static uint64_t make_key(int layer, int expert_id) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(layer)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(expert_id));
    }
    static int slot_owner(Tier t) { return t == Tier::GPU0_SLOT ? 0 : 1; }

    bool find_free_slot(int gpu, int & out_slot) const;
    int  pick_victim(int gpu, uint64_t threshold, uint64_t incoming_freq) const;
    void update_pct(PhaseTelemetry & st);

    CacheConfig cfg_;
    CacheTelemetry tel_;
    std::unordered_map<uint64_t, Entry> entries_;
    std::vector<std::vector<uint64_t>> gpu_slot_keys_; // [2][gpu_slots_per_gpu], sentinel
    size_t pinned_l2_used_ = 0;
    uint64_t tick_ = 0;
    size_t scratch_cursor_[2] = { 0, 0 };
};

} // namespace t4x2
