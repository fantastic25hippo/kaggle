#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace t4x2 {

constexpr int64_t kRingHardCapMib = 3072;
constexpr int kPinnedCopyWorkers = 4;

struct RingConfig {
    int64_t ring_mib = 1280; // default 1024-1536; hard assert <= 3072
    int     n_slots  = 2;    // double or quad buffered
    int     copy_threads = kPinnedCopyWorkers;
};

struct RingStageRequest {
    const void * src = nullptr;
    size_t       len = 0;
    int          slot = 0;
    size_t       slot_offset = 0;
};

class PinnedRing {
public:
    explicit PinnedRing(const RingConfig & cfg = {});
    ~PinnedRing();

    PinnedRing(const PinnedRing &) = delete;
    PinnedRing & operator=(const PinnedRing &) = delete;

    size_t ring_bytes() const { return ring_bytes_; }
    size_t slot_bytes() const { return slot_bytes_; }
    int    n_slots() const { return cfg_.n_slots; }
    int    copy_threads() const { return cfg_.copy_threads; }

    void * slot_ptr(int slot) const;
    size_t slot_capacity() const { return slot_bytes_; }

    // Parallel 4-thread pageable -> pinned staging copy.
    void stage_parallel(const std::vector<RingStageRequest> & requests);
    void stage_chunk(const void * src, size_t len, int slot, size_t slot_offset = 0);

    // Dedicated stream_h2d async H2D enqueue; CPU mock performs memcpy when CUDA is not enabled.
    bool enqueue_h2d(int slot, void * device_dst, size_t len, size_t slot_offset = 0);
    void sync_h2d();
    bool h2d_in_flight() const;
    void * stream_h2d_handle() const;

    uint64_t staged_bytes() const { return staged_bytes_; }
    uint64_t h2d_bytes() const { return h2d_bytes_; }
    uint64_t h2d_enqueues() const { return h2d_enqueues_; }

private:
    RingConfig cfg_;
    size_t ring_bytes_ = 0;
    size_t slot_bytes_ = 0;
    uint8_t * base_ = nullptr;
    mutable std::mutex mu_;

#ifdef T4X2_ENABLE_CUDA
    void * cuda_stream_h2d_ = nullptr;
    std::vector<void *> cuda_events_;
    std::vector<bool> event_in_flight_;
#else
    void * mock_stream_h2d_ = nullptr;
#endif
    std::vector<bool> slot_in_flight_;
    uint64_t staged_bytes_ = 0;
    uint64_t h2d_bytes_ = 0;
    uint64_t h2d_enqueues_ = 0;
};

} // namespace t4x2
