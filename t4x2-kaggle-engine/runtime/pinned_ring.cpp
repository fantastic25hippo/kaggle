#include "pinned_ring.hpp"

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>

#ifdef T4X2_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

namespace t4x2 {

PinnedRing::PinnedRing(const RingConfig & cfg) : cfg_(cfg) {
    if (cfg_.ring_mib <= 0 || cfg_.ring_mib > kRingHardCapMib) {
        throw std::invalid_argument("PinnedRing: ring_mib exceeds hard cap 3072 MiB");
    }
    if (cfg_.n_slots < 2 || cfg_.n_slots > 8) {
        throw std::invalid_argument("PinnedRing: n_slots must be in [2, 8]");
    }
    if (cfg_.copy_threads != kPinnedCopyWorkers) {
        throw std::invalid_argument("PinnedRing: copy_threads must be 4");
    }
    ring_bytes_ = static_cast<size_t>(cfg_.ring_mib) * 1024ull * 1024ull;
    slot_bytes_ = (ring_bytes_ / static_cast<size_t>(cfg_.n_slots)) & ~size_t(4095);
    if (slot_bytes_ < 4096) {
        throw std::invalid_argument("PinnedRing: slot size too small");
    }

#ifdef T4X2_ENABLE_CUDA
    void * pinned = nullptr;
    cudaError_t err = cudaHostAlloc(&pinned, ring_bytes_, cudaHostAllocDefault);
    if (err != cudaSuccess || pinned == nullptr) {
        throw std::runtime_error(std::string("PinnedRing: cudaHostAlloc failed: ") + cudaGetErrorString(err));
    }
    base_ = static_cast<uint8_t *>(pinned);
    cudaStream_t stream = nullptr;
    err = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (err != cudaSuccess || stream == nullptr) {
        cudaFreeHost(base_);
        base_ = nullptr;
        throw std::runtime_error(std::string("PinnedRing: cudaStreamCreateWithFlags failed: ") + cudaGetErrorString(err));
    }
    cuda_stream_h2d_ = static_cast<void *>(stream);
    cuda_events_.assign(static_cast<size_t>(cfg_.n_slots), nullptr);
    event_in_flight_.assign(static_cast<size_t>(cfg_.n_slots), false);
    for (int i = 0; i < cfg_.n_slots; ++i) {
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            throw std::runtime_error("PinnedRing: cudaEventCreateWithFlags failed");
        }
        cuda_events_[static_cast<size_t>(i)] = static_cast<void *>(ev);
    }
#else
    void * p = nullptr;
    const int rc = posix_memalign(&p, 4096, ring_bytes_);
    if (rc != 0 || p == nullptr) {
        throw std::runtime_error("PinnedRing: posix_memalign(4096) failed");
    }
    base_ = static_cast<uint8_t *>(p);
    mock_stream_h2d_ = reinterpret_cast<void *>(static_cast<uintptr_t>(1));
#endif
    slot_in_flight_.assign(static_cast<size_t>(cfg_.n_slots), false);
}

PinnedRing::~PinnedRing() {
    sync_h2d();
#ifdef T4X2_ENABLE_CUDA
    for (void * ev : cuda_events_) {
        if (ev != nullptr) {
            cudaEventDestroy(static_cast<cudaEvent_t>(ev));
        }
    }
    if (cuda_stream_h2d_ != nullptr) {
        cudaStreamDestroy(static_cast<cudaStream_t>(cuda_stream_h2d_));
    }
    if (base_ != nullptr) {
        cudaFreeHost(base_);
    }
#else
    if (base_ != nullptr) {
        std::free(base_);
    }
#endif
    base_ = nullptr;
}

void * PinnedRing::slot_ptr(int slot) const {
    if (slot < 0 || slot >= cfg_.n_slots) {
        throw std::out_of_range("PinnedRing: slot index out of range");
    }
    return base_ + static_cast<size_t>(slot) * slot_bytes_;
}

void PinnedRing::stage_chunk(const void * src, size_t len, int slot, size_t slot_offset) {
    if (src == nullptr && len > 0) {
        throw std::invalid_argument("PinnedRing::stage_chunk: null src");
    }
    if (slot_offset > slot_bytes_ || len > slot_bytes_ - slot_offset) {
        throw std::out_of_range("PinnedRing::stage_chunk: chunk exceeds slot capacity");
    }
    uint8_t * dst = static_cast<uint8_t *>(slot_ptr(slot)) + slot_offset;
    if (len > 0) {
        std::memcpy(dst, src, len);
    }
    std::lock_guard<std::mutex> lock(mu_);
    staged_bytes_ += len;
}

void PinnedRing::stage_parallel(const std::vector<RingStageRequest> & requests) {
    if (requests.empty()) {
        return;
    }
    // Validate up-front so worker threads only perform memcpy.
    for (const RingStageRequest & r : requests) {
        if (r.src == nullptr && r.len > 0) {
            throw std::invalid_argument("PinnedRing::stage_parallel: null src");
        }
        if (r.slot < 0 || r.slot >= cfg_.n_slots) {
            throw std::out_of_range("PinnedRing::stage_parallel: slot out of range");
        }
        if (r.slot_offset > slot_bytes_ || r.len > slot_bytes_ - r.slot_offset) {
            throw std::out_of_range("PinnedRing::stage_parallel: chunk exceeds slot capacity");
        }
    }
    const int n_threads = cfg_.copy_threads;
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(n_threads));
    for (int t = 0; t < n_threads; ++t) {
        workers.emplace_back([this, &requests, t, n_threads] {
            for (size_t i = static_cast<size_t>(t); i < requests.size(); i += static_cast<size_t>(n_threads)) {
                const RingStageRequest & r = requests[i];
                uint8_t * dst = static_cast<uint8_t *>(slot_ptr(r.slot)) + r.slot_offset;
                if (r.len > 0) {
                    std::memcpy(dst, r.src, r.len);
                }
            }
        });
    }
    for (auto & w : workers) {
        w.join();
    }
    std::lock_guard<std::mutex> lock(mu_);
    for (const RingStageRequest & r : requests) {
        staged_bytes_ += r.len;
    }
}

bool PinnedRing::enqueue_h2d(int slot, void * device_dst, size_t len, size_t slot_offset) {
    if (slot < 0 || slot >= cfg_.n_slots) {
        throw std::out_of_range("PinnedRing::enqueue_h2d: slot out of range");
    }
    if (device_dst == nullptr && len > 0) {
        throw std::invalid_argument("PinnedRing::enqueue_h2d: null device destination");
    }
    if (slot_offset > slot_bytes_ || len > slot_bytes_ - slot_offset) {
        throw std::out_of_range("PinnedRing::enqueue_h2d: chunk exceeds slot capacity");
    }
    const void * src = static_cast<uint8_t *>(slot_ptr(slot)) + slot_offset;
    {
        std::lock_guard<std::mutex> lock(mu_);
        slot_in_flight_[static_cast<size_t>(slot)] = true;
    }
#ifdef T4X2_ENABLE_CUDA
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream_h2d_);
    cudaError_t err = cudaMemcpyAsync(device_dst, src, len, cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) {
        std::lock_guard<std::mutex> lock(mu_);
        slot_in_flight_[static_cast<size_t>(slot)] = false;
        throw std::runtime_error(std::string("PinnedRing: cudaMemcpyAsync failed: ") + cudaGetErrorString(err));
    }
    cudaEvent_t ev = static_cast<cudaEvent_t>(cuda_events_[static_cast<size_t>(slot)]);
    err = cudaEventRecord(ev, stream);
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("PinnedRing: cudaEventRecord failed: ") + cudaGetErrorString(err));
    }
    event_in_flight_[static_cast<size_t>(slot)] = true;
#else
    if (len > 0) {
        std::memcpy(device_dst, src, len);
    }
#endif
    std::lock_guard<std::mutex> lock(mu_);
    h2d_bytes_ += len;
    h2d_enqueues_++;
    return true;
}

void PinnedRing::sync_h2d() {
    std::lock_guard<std::mutex> lock(mu_);
#ifdef T4X2_ENABLE_CUDA
    if (cuda_stream_h2d_ == nullptr) {
        return;
    }
    cudaStreamSynchronize(static_cast<cudaStream_t>(cuda_stream_h2d_));
    for (size_t i = 0; i < event_in_flight_.size(); ++i) {
        if (event_in_flight_[i]) {
            cudaEventSynchronize(static_cast<cudaEvent_t>(cuda_events_[i]));
            event_in_flight_[i] = false;
        }
        slot_in_flight_[i] = false;
    }
#else
    for (size_t i = 0; i < slot_in_flight_.size(); ++i) {
        slot_in_flight_[i] = false;
    }
#endif
}

bool PinnedRing::h2d_in_flight() const {
    std::lock_guard<std::mutex> lock(mu_);
    for (bool b : slot_in_flight_) {
        if (b) {
            return true;
        }
    }
    return false;
}

void * PinnedRing::stream_h2d_handle() const {
#ifdef T4X2_ENABLE_CUDA
    return cuda_stream_h2d_;
#else
    return mock_stream_h2d_;
#endif
}

} // namespace t4x2
