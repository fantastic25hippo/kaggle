#include "tiered_expert_cache.hpp"

#include <limits>
#include <stdexcept>

namespace t4x2 {

namespace {
constexpr uint64_t kEmptySlot = std::numeric_limits<uint64_t>::max();
}

TieredExpertCache::TieredExpertCache(const CacheConfig & cfg) : cfg_(cfg) {
    if (cfg_.gpu_slots_per_gpu == 0) {
        throw std::invalid_argument("TieredExpertCache: gpu_slots_per_gpu must be > 0");
    }
    if (cfg_.scratch_slots_per_gpu < 2) {
        throw std::invalid_argument("TieredExpertCache: need double-buffered scratch (>=2)");
    }
    if (cfg_.hot_freq_threshold == 0) {
        throw std::invalid_argument("TieredExpertCache: hot_freq_threshold must be > 0");
    }
    gpu_slot_keys_.assign(2, std::vector<uint64_t>(cfg_.gpu_slots_per_gpu, kEmptySlot));
}

void TieredExpertCache::reset_telemetry() {
    tel_ = CacheTelemetry {};
}

Tier TieredExpertCache::tier_of(int layer, int expert_id) const {
    const auto it = entries_.find(make_key(layer, expert_id));
    return it == entries_.end() ? Tier::PAGEABLE_RAM : it->second.tier;
}

bool TieredExpertCache::is_resident(int layer, int expert_id) const {
    const Tier t = tier_of(layer, expert_id);
    return t == Tier::GPU0_SLOT || t == Tier::GPU1_SLOT;
}

size_t TieredExpertCache::used_gpu_slots(int gpu) const {
    if (gpu < 0 || gpu > 1) {
        return 0;
    }
    size_t n = 0;
    for (uint64_t k : gpu_slot_keys_[static_cast<size_t>(gpu)]) {
        if (k != kEmptySlot) {
            ++n;
        }
    }
    return n;
}

bool TieredExpertCache::find_free_slot(int gpu, int & out_slot) const {
    const auto & row = gpu_slot_keys_[static_cast<size_t>(gpu)];
    for (size_t i = 0; i < row.size(); ++i) {
        if (row[i] == kEmptySlot) {
            out_slot = static_cast<int>(i);
            return true;
        }
    }
    return false;
}

// Returns slot index of the frequency-weighted + LRU victim that is safe to evict, or -1.
int TieredExpertCache::pick_victim(int gpu, uint64_t threshold, uint64_t incoming_freq) const {
    const auto & row = gpu_slot_keys_[static_cast<size_t>(gpu)];
    int best_slot = -1;
    uint64_t best_freq = 0;
    uint64_t best_tick = 0;
    for (size_t i = 0; i < row.size(); ++i) {
        if (row[i] == kEmptySlot) {
            continue;
        }
        const auto it = entries_.find(row[i]);
        if (it == entries_.end()) {
            continue;
        }
        const Entry & e = it->second;
        // Protect hot entries: never evict a slot whose frequency is at/above threshold.
        if (e.freq >= threshold || e.freq > incoming_freq) {
            continue;
        }
        if (best_slot < 0 || e.freq < best_freq || (e.freq == best_freq && e.last_tick < best_tick)) {
            best_slot = static_cast<int>(i);
            best_freq = e.freq;
            best_tick = e.last_tick;
        }
    }
    return best_slot;
}

void TieredExpertCache::update_pct(PhaseTelemetry & st) {
    const uint64_t n = st.hits + st.misses;
    st.global_hit_pct_count = n > 0 ? 100.0 * static_cast<double>(st.hits) / static_cast<double>(n) : 0.0;
    const uint64_t bytes = st.hit_bytes + st.miss_bytes;
    st.global_hit_pct_bytes = bytes > 0 ? 100.0 * static_cast<double>(st.hit_bytes) / static_cast<double>(bytes) : 0.0;
    for (int g = 0; g < 2; ++g) {
        const uint64_t acc = st.gpu_accesses[g];
        st.per_gpu_hit_pct[g] = acc > 0
            ? 100.0 * static_cast<double>(st.gpu_hits[g]) / static_cast<double>(acc)
            : 0.0;
    }
}

Tier TieredExpertCache::access(int layer, int expert_id, size_t expert_bytes, Phase phase) {
    const uint64_t key = make_key(layer, expert_id);
    ++tick_;
    PhaseTelemetry & st = (phase == Phase::PP) ? tel_.pp : tel_.tg;

    auto it = entries_.find(key);
    if (it != entries_.end() && (it->second.tier == Tier::GPU0_SLOT || it->second.tier == Tier::GPU1_SLOT)) {
        Entry & e = it->second;
        const int g = slot_owner(e.tier);
        // Hot hit path: zero evictions, only frequency + recency update.
        e.freq++;
        e.last_tick = tick_;
        e.bytes = expert_bytes;
        st.hits++;
        st.hit_bytes += expert_bytes;
        st.gpu_hits[g]++;
        st.gpu_hit_bytes[g] += expert_bytes;
        st.gpu_accesses[g]++;
        st.gpu_access_bytes[g] += expert_bytes;
        update_pct(st);
        return e.tier;
    }

    // Miss: serve from host tier through pre-allocated scratch; may admit/promote to a GPU slot.
    Entry * entry = nullptr;
    if (it != entries_.end()) {
        entry = &it->second;
        entry->freq++;
        entry->last_tick = tick_;
        entry->bytes = expert_bytes;
    } else {
        Entry ne;
        ne.layer = layer;
        ne.expert = expert_id;
        ne.tier = Tier::PAGEABLE_RAM;
        ne.freq = 1;
        ne.last_tick = tick_;
        ne.bytes = expert_bytes;
        entry = &entries_.emplace(key, ne).first->second;
    }

    const int preferred_gpu = static_cast<int>(static_cast<uint32_t>(expert_id) & 1u);
    st.misses++;
    st.miss_bytes += expert_bytes;
    st.gpu_accesses[preferred_gpu]++;
    st.gpu_access_bytes[preferred_gpu] += expert_bytes;
    st.h2d_miss_bytes += expert_bytes;

    // If it was pageable and pinned L2 has room and it has been seen before, pin it.
    if (entry->tier == Tier::PAGEABLE_RAM) {
        tel_.pageable_cold_reads++;
        if (entry->freq >= 2 && pinned_l2_used_ < cfg_.pinned_l2_slots) {
            entry->tier = Tier::PINNED_L2;
            pinned_l2_used_++;
        }
    }

    // Try admission to preferred GPU then the peer GPU.
    int target_gpu = -1;
    int target_slot = -1;
    for (int pass = 0; pass < 2 && target_gpu < 0; ++pass) {
        const int gpu = (preferred_gpu + pass) % 2;
        int free_slot = -1;
        if (find_free_slot(gpu, free_slot)) {
            target_gpu = gpu;
            target_slot = free_slot;
            break;
        }
        const int victim_slot = pick_victim(gpu, cfg_.hot_freq_threshold, entry->freq);
        if (victim_slot >= 0) {
            const uint64_t vkey = gpu_slot_keys_[static_cast<size_t>(gpu)][static_cast<size_t>(victim_slot)];
            auto vit = entries_.find(vkey);
            if (vit != entries_.end()) {
                Entry & v = vit->second;
                // Demote victim: PINNED_L2 if room, else PAGEABLE_RAM.
                if (pinned_l2_used_ < cfg_.pinned_l2_slots) {
                    v.tier = Tier::PINNED_L2;
                    pinned_l2_used_++;
                } else {
                    v.tier = Tier::PAGEABLE_RAM;
                }
                v.slot = -1;
                gpu_slot_keys_[static_cast<size_t>(gpu)][static_cast<size_t>(victim_slot)] = kEmptySlot;
                tel_.demotions++;
            }
            target_gpu = gpu;
            target_slot = victim_slot;
            break;
        }
    }

    if (target_gpu >= 0) {
        if (entry->tier == Tier::PINNED_L2 && pinned_l2_used_ > 0) {
            pinned_l2_used_--;
        }
        entry->tier = target_gpu == 0 ? Tier::GPU0_SLOT : Tier::GPU1_SLOT;
        entry->slot = target_slot;
        gpu_slot_keys_[static_cast<size_t>(target_gpu)][static_cast<size_t>(target_slot)] = key;
        tel_.promotions++;
    } else {
        // No safe eviction candidate: use pre-allocated double-buffered scratch only.
        entry->slot = -1;
        scratch_cursor_[preferred_gpu] =
            (scratch_cursor_[preferred_gpu] + 1) % cfg_.scratch_slots_per_gpu;
        tel_.scratch_uses++;
    }
    // hot_eviction_on_miss_count remains 0: pick_victim never selects hot slots.
    update_pct(st);
    return entry->tier;
}

} // namespace t4x2
