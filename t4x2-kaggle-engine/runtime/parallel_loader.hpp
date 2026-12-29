#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace t4x2 {

constexpr size_t kLoaderPageAlign = 4096;

// Anonymous 4096-aligned allocation (no mmap, no /tmp backing).
struct AlignedBuffer {
    uint8_t * data = nullptr;
    size_t    size = 0;

    AlignedBuffer() = default;
    explicit AlignedBuffer(size_t bytes);
    ~AlignedBuffer();

    AlignedBuffer(const AlignedBuffer &) = delete;
    AlignedBuffer & operator=(const AlignedBuffer &) = delete;
    AlignedBuffer(AlignedBuffer && other) noexcept;
    AlignedBuffer & operator=(AlignedBuffer && other) noexcept;
};

struct LoadRange {
    uint64_t offset = 0;
    uint64_t length = 0;
};

struct LoaderStats {
    uint64_t bytes_read          = 0;
    uint64_t chunks_read         = 0;
    uint64_t fadvise_dontneed_calls = 0;
    uint64_t fds_opened          = 0;
    uint64_t distinct_fds        = 0;
    uint64_t bytes_written       = 0; // always 0: read-only loader
};

struct LoaderOptions {
    // Production contract is N=16-32 separate per-worker open() file descriptors.
    int n_workers = 16;
    size_t chunk_bytes = 1ull * 1024 * 1024;
    // Optional test hook invoked once per worker immediately after its private open().
    std::function<void(int worker_id, int fd)> fd_observer;
};

// Zero-disk-write, no-mmap GGUF range loader. Each worker owns a private O_RDONLY fd and
// performs pread() on that fd only, then posix_fadvise(fd, off, len, POSIX_FADV_DONTNEED)
// after every completed chunk.
class ParallelGgufLoader {
public:
    static constexpr int kDefaultWorkers = 16;
    static constexpr int kMaxWorkers     = 32;

    explicit ParallelGgufLoader(const std::string & path, LoaderOptions options = {});

    const std::string & path() const { return path_; }
    int n_workers() const { return options_.n_workers; }
    size_t chunk_bytes() const { return options_.chunk_bytes; }

    // Allocates anonymous posix_memalign(4096) buffers and reads all ranges into them.
    std::vector<AlignedBuffer> load(const std::vector<LoadRange> & ranges);

    // Reads ranges into caller-provided buffers (must be sized for each range).
    void read_into(const std::vector<LoadRange> & ranges, const std::vector<uint8_t *> & dsts);

    const LoaderStats & stats() const { return stats_; }

private:
    std::string path_;
    LoaderOptions options_;
    LoaderStats stats_;
};

} // namespace t4x2
