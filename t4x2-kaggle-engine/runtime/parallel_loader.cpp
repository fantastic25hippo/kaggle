#include "parallel_loader.hpp"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace t4x2 {

AlignedBuffer::AlignedBuffer(size_t bytes) : size(bytes) {
    if (bytes == 0) {
        return;
    }
    void * p = nullptr;
    const int rc = posix_memalign(&p, kLoaderPageAlign, bytes);
    if (rc != 0 || p == nullptr) {
        throw std::runtime_error("posix_memalign(4096) failed");
    }
    data = static_cast<uint8_t *>(p);
}

AlignedBuffer::~AlignedBuffer() {
    if (data != nullptr) {
        std::free(data);
        data = nullptr;
        size = 0;
    }
}

AlignedBuffer::AlignedBuffer(AlignedBuffer && other) noexcept : data(other.data), size(other.size) {
    other.data = nullptr;
    other.size = 0;
}

AlignedBuffer & AlignedBuffer::operator=(AlignedBuffer && other) noexcept {
    if (this != &other) {
        if (data != nullptr) {
            std::free(data);
        }
        data = other.data;
        size = other.size;
        other.data = nullptr;
        other.size = 0;
    }
    return *this;
}

ParallelGgufLoader::ParallelGgufLoader(const std::string & path, LoaderOptions options)
    : path_(path), options_(std::move(options)) {
    if (options_.n_workers < 1 || options_.n_workers > kMaxWorkers) {
        throw std::invalid_argument("ParallelGgufLoader: n_workers must be in [1, 32]");
    }
    if (options_.chunk_bytes == 0) {
        throw std::invalid_argument("ParallelGgufLoader: chunk_bytes must be > 0");
    }
    if (path_.empty()) {
        throw std::invalid_argument("ParallelGgufLoader: empty path");
    }
}

std::vector<AlignedBuffer> ParallelGgufLoader::load(const std::vector<LoadRange> & ranges) {
    std::vector<AlignedBuffer> buffers;
    buffers.reserve(ranges.size());
    std::vector<uint8_t *> dsts;
    dsts.reserve(ranges.size());
    for (const LoadRange & r : ranges) {
        buffers.emplace_back(static_cast<size_t>(r.length));
        dsts.push_back(buffers.back().data);
    }
    read_into(ranges, dsts);
    return buffers;
}

void ParallelGgufLoader::read_into(const std::vector<LoadRange> & ranges,
                                   const std::vector<uint8_t *> & dsts) {
    if (ranges.size() != dsts.size()) {
        throw std::invalid_argument("ParallelGgufLoader::read_into: ranges/dsts size mismatch");
    }

    // Validate file size once (read-only metadata).
    struct stat st {};
    if (::stat(path_.c_str(), &st) != 0) {
        throw std::runtime_error("ParallelGgufLoader: stat failed: " + path_);
    }
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);
    uint64_t total_chunks = 0;
    for (const LoadRange & r : ranges) {
        if (r.length > 0 && (r.offset > file_size || r.length > file_size - r.offset)) {
            throw std::runtime_error("ParallelGgufLoader: range exceeds file size");
        }
        if (r.length > 0) {
            total_chunks += (r.length + options_.chunk_bytes - 1) / options_.chunk_bytes;
        }
    }

    stats_ = LoaderStats {};
    if (total_chunks == 0) {
        return;
    }

    const int n_workers = options_.n_workers;
    std::vector<uint64_t> worker_bytes(n_workers, 0);
    std::vector<uint64_t> worker_chunks(n_workers, 0);
    std::vector<uint64_t> worker_fadvise(n_workers, 0);
    std::vector<int> worker_fd(n_workers, -1);
    std::vector<std::exception_ptr> errors(n_workers, nullptr);

    std::mutex barrier_mu;
    std::condition_variable barrier_cv;
    int opened = 0;

    auto worker_fn = [&](int wid) {
        const int fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
        {
            std::lock_guard<std::mutex> lock(barrier_mu);
            worker_fd[wid] = fd;
            ++opened;
        }
        barrier_cv.notify_all();
        {
            std::unique_lock<std::mutex> lock(barrier_mu);
            barrier_cv.wait(lock, [&] { return opened == n_workers; });
        }
        if (fd < 0) {
            errors[wid] = std::make_exception_ptr(
                std::runtime_error("ParallelGgufLoader: separate-fd open failed"));
            return;
        }
        if (options_.fd_observer) {
            options_.fd_observer(wid, fd);
        }
        try {
            uint64_t global_chunk = 0;
            for (size_t ri = 0; ri < ranges.size(); ++ri) {
                const LoadRange & r = ranges[ri];
                if (r.length == 0) {
                    continue;
                }
                uint8_t * dst = dsts[ri];
                if (dst == nullptr) {
                    throw std::runtime_error("ParallelGgufLoader: null destination");
                }
                for (uint64_t off = 0; off < r.length; off += options_.chunk_bytes, ++global_chunk) {
                    if (static_cast<int>(global_chunk % n_workers) != wid) {
                        continue;
                    }
                    const uint64_t chunk_len =
                        std::min<uint64_t>(options_.chunk_bytes, r.length - off);
                    const uint64_t file_off = r.offset + off;
                    uint64_t done = 0;
                    while (done < chunk_len) {
                        const ssize_t n = ::pread(fd, dst + off + done,
                                                  static_cast<size_t>(chunk_len - done),
                                                  static_cast<off_t>(file_off + done));
                        if (n < 0) {
                            if (errno == EINTR) {
                                continue;
                            }
                            throw std::runtime_error("ParallelGgufLoader: pread failed");
                        }
                        if (n == 0) {
                            throw std::runtime_error("ParallelGgufLoader: unexpected EOF");
                        }
                        done += static_cast<uint64_t>(n);
                    }
                    // Drop this chunk from the page cache immediately after the read.
                    const int adv = ::posix_fadvise(fd, static_cast<off_t>(file_off),
                                                    static_cast<off_t>(chunk_len),
                                                    POSIX_FADV_DONTNEED);
                    (void) adv;
                    worker_fadvise[wid]++;
                    worker_bytes[wid] += chunk_len;
                    worker_chunks[wid]++;
                }
            }
        } catch (...) {
            errors[wid] = std::current_exception();
        }
        ::close(fd);
    };

    std::vector<std::thread> threads;
    threads.reserve(n_workers);
    for (int i = 0; i < n_workers; ++i) {
        threads.emplace_back(worker_fn, i);
    }
    for (auto & t : threads) {
        t.join();
    }

    for (auto & e : errors) {
        if (e) {
            std::rethrow_exception(e);
        }
    }

    std::set<int> fds;
    for (int i = 0; i < n_workers; ++i) {
        if (worker_fd[i] >= 0) {
            fds.insert(worker_fd[i]);
        }
        stats_.bytes_read += worker_bytes[i];
        stats_.chunks_read += worker_chunks[i];
        stats_.fadvise_dontneed_calls += worker_fadvise[i];
    }
    stats_.fds_opened = static_cast<uint64_t>(n_workers);
    stats_.distinct_fds = fds.size();
    stats_.bytes_written = 0;
}

} // namespace t4x2
