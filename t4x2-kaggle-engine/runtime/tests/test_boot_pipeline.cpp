#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <exception>
#include <fcntl.h>
#include <functional>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const std::string & msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        ++g_failures;
    }
}

constexpr size_t T4X2_BOOT_STAGE_SLOTS = 8;

struct tensor_info {
    int32_t il = 0;
    int32_t role = 0;
    std::string path;
    size_t file_offs = 0;
    int64_t ne[2] = {0, 0};
    int32_t n_expert = 0;
    int axis = 1;
    int64_t ne_dev[2] = {0, 0};
    size_t row_full = 0;
    size_t row_dev[2] = {0, 0};
    size_t shard_bytes[2] = {0, 0};
    size_t full_expert_bytes = 0;
    uint8_t * cold_shard[2] = {nullptr, nullptr};
};

struct split_job {
    int32_t ti = 0;
    int32_t e_lo = 0;
    int32_t e_hi = 0;
};

void scatter_split_chunk(const tensor_info & ti, size_t tensor_off, const uint8_t * src, size_t len,
                         const int32_t n_hot) {
    const size_t exp_full = (size_t) ti.ne[1] * ti.row_full;
    for (size_t done = 0; done < len;) {
        const size_t o = tensor_off + done;
        const size_t e = o / exp_full;
        const size_t rem = o % exp_full;
        const size_t row = rem / ti.row_full;
        const size_t inrow = rem % ti.row_full;
        size_t take = 0;
        uint8_t * dst = nullptr;
        if (ti.axis == 1) {
            const size_t rows0 = (size_t) ti.ne_dev[0];
            const int dev = row < rows0 ? 0 : 1;
            const size_t row_local = dev == 0 ? row : row - rows0;
            take = std::min(len - done, ti.row_full - inrow);
            dst = ti.cold_shard[dev] + (e - (size_t) n_hot) * ti.shard_bytes[dev] + row_local * ti.row_full + inrow;
        } else {
            const size_t slice0 = ti.row_dev[0];
            int dev = 0;
            size_t start = 0;
            size_t slen = slice0;
            if (inrow >= slice0) {
                dev = 1;
                start = slice0;
                slen = ti.row_dev[1];
            }
            take = std::min(len - done, start + slen - inrow);
            dst = ti.cold_shard[dev] + (e - (size_t) n_hot) * ti.shard_bytes[dev] + row * slen + (inrow - start);
        }
        std::memcpy(dst, src + done, take);
        done += take;
    }
}

void shard_hot_chunk(const tensor_info & ti, const uint8_t * src, int32_t n_exp,
                     uint8_t * dst0, uint8_t * dst1) {
    if (ti.axis == 1) {
        const size_t s0 = ti.shard_bytes[0];
        const size_t s1 = ti.shard_bytes[1];
        for (int32_t k = 0; k < n_exp; ++k) {
            const uint8_t * exp_src = src + (size_t) k * ti.full_expert_bytes;
            std::memcpy(dst0 + (size_t) k * s0, exp_src, s0);
            std::memcpy(dst1 + (size_t) k * s1, exp_src + s0, s1);
        }
    } else {
        const size_t r0 = ti.row_dev[0];
        const size_t r1 = ti.row_dev[1];
        const size_t total_rows = (size_t) n_exp * (size_t) ti.ne[1];
        for (size_t r = 0; r < total_rows; ++r) {
            const uint8_t * row_src = src + r * ti.row_full;
            std::memcpy(dst0 + r * r0, row_src, r0);
            std::memcpy(dst1 + r * r1, row_src + r0, r1);
        }
    }
}

std::vector<split_job> interleave_split_jobs(const std::vector<split_job> & hot_jobs,
                                             const std::vector<split_job> & cold_jobs) {
    std::vector<split_job> out;
    out.reserve(hot_jobs.size() + cold_jobs.size());
    size_t hi = 0;
    size_t ci = 0;
    while (hi < hot_jobs.size() || ci < cold_jobs.size()) {
        if (hi < hot_jobs.size() &&
            (ci >= cold_jobs.size() || hi * cold_jobs.size() <= ci * hot_jobs.size())) {
            out.push_back(hot_jobs[hi++]);
        } else {
            out.push_back(cold_jobs[ci++]);
        }
    }
    return out;
}

struct hot_upload_queue {
    struct stage_slot {
        std::vector<uint8_t> dev_buf[2];
        int32_t ti = -1;
        int32_t e_lo = 0;
        int32_t e_hi = 0;
        int remaining = 0;
    };

    std::vector<stage_slot> slots;
    std::mutex mu;
    std::condition_variable cv_free;
    std::condition_variable cv_dev[2];
    std::deque<size_t> free_slots;
    std::deque<size_t> dev_queue[2];
    bool producers_done = false;
    bool aborted = false;

    explicit hot_upload_queue(size_t n_slots) : slots(n_slots) {
        for (size_t i = 0; i < n_slots; ++i) {
            free_slots.push_back(i);
        }
    }

    bool acquire_slot(size_t & slot_id) {
        std::unique_lock<std::mutex> lk(mu);
        cv_free.wait(lk, [&]() { return aborted || !free_slots.empty(); });
        if (aborted) {
            return false;
        }
        slot_id = free_slots.front();
        free_slots.pop_front();
        return true;
    }

    void release_unused_slot(size_t slot_id) {
        {
            std::lock_guard<std::mutex> lk(mu);
            free_slots.push_back(slot_id);
        }
        cv_free.notify_one();
    }

    void enqueue_slot(size_t slot_id) {
        {
            std::lock_guard<std::mutex> lk(mu);
            if (aborted) {
                free_slots.push_back(slot_id);
                return;
            }
            slots[slot_id].remaining = 2;
            dev_queue[0].push_back(slot_id);
            dev_queue[1].push_back(slot_id);
        }
        cv_dev[0].notify_one();
        cv_dev[1].notify_one();
    }

    bool pop_dev(int dev, size_t & slot_id) {
        std::unique_lock<std::mutex> lk(mu);
        cv_dev[dev].wait(lk, [&]() { return aborted || !dev_queue[dev].empty() || producers_done; });
        if (aborted || dev_queue[dev].empty()) {
            return false;
        }
        slot_id = dev_queue[dev].front();
        dev_queue[dev].pop_front();
        return true;
    }

    void release_dev(size_t slot_id) {
        bool freed = false;
        {
            std::lock_guard<std::mutex> lk(mu);
            if (--slots[slot_id].remaining == 0) {
                free_slots.push_back(slot_id);
                freed = true;
            }
        }
        if (freed) {
            cv_free.notify_one();
        }
    }

    void mark_producers_done() {
        {
            std::lock_guard<std::mutex> lk(mu);
            producers_done = true;
        }
        cv_dev[0].notify_all();
        cv_dev[1].notify_all();
    }

    void abort() {
        {
            std::lock_guard<std::mutex> lk(mu);
            aborted = true;
        }
        cv_free.notify_all();
        cv_dev[0].notify_all();
        cv_dev[1].notify_all();
    }
};

struct boot_run_stats {
    double pct_elapsed_s[4] = {0.0, 0.0, 0.0, 0.0};
    double total_ms = 0.0;
    int max_in_flight_gpus = 0;
    size_t staging_slots_allocated = 0;
    bool cleanup_ran = false;
};

struct synthetic_fixture {
    std::string path;
    std::vector<tensor_info> tensors;
    std::vector<uint8_t> raw_file;
    std::vector<std::array<std::vector<uint8_t>, 2>> hot_banks;
    std::vector<std::array<std::vector<uint8_t>, 2>> cold_pools;

    ~synthetic_fixture() {
        if (!path.empty()) {
            ::unlink(path.c_str());
        }
    }
};

synthetic_fixture make_fixture(const std::string & tag, int n_tensors, int32_t n_expert,
                               int32_t n_hot, bool truncate_last_tensor = false) {
    synthetic_fixture fx;
    fx.path = "/tmp/t4x2_boot_test_" + tag + "_" + std::to_string(::getpid()) + ".bin";
    fx.tensors.resize((size_t) n_tensors);
    fx.hot_banks.resize((size_t) n_tensors);
    fx.cold_pools.resize((size_t) n_tensors);

    size_t file_off = 0;
    for (int i = 0; i < n_tensors; ++i) {
        tensor_info & ti = fx.tensors[(size_t) i];
        ti.il = i / 2;
        ti.role = i % 2;
        ti.path = fx.path;
        ti.file_offs = file_off;
        ti.n_expert = n_expert;
        ti.axis = (i % 2 == 0) ? 1 : 0; // test both SPLIT_AXIS_1 and SPLIT_AXIS_0
        ti.ne[0] = 64;
        ti.ne[1] = 16;
        ti.row_full = 64;
        if (ti.axis == 1) {
            ti.ne_dev[0] = 8;
            ti.ne_dev[1] = 8;
            ti.row_dev[0] = ti.row_full;
            ti.row_dev[1] = ti.row_full;
            ti.shard_bytes[0] = (size_t) ti.ne_dev[0] * ti.row_full;
            ti.shard_bytes[1] = (size_t) ti.ne_dev[1] * ti.row_full;
        } else {
            ti.ne_dev[0] = 32;
            ti.ne_dev[1] = 32;
            ti.row_dev[0] = 32;
            ti.row_dev[1] = 32;
            ti.shard_bytes[0] = (size_t) ti.ne[1] * ti.row_dev[0];
            ti.shard_bytes[1] = (size_t) ti.ne[1] * ti.row_dev[1];
        }
        ti.full_expert_bytes = (size_t) ti.ne[1] * ti.row_full;

        const size_t t_bytes = (size_t) n_expert * ti.full_expert_bytes;
        const size_t old_sz = fx.raw_file.size();
        fx.raw_file.resize(old_sz + t_bytes);
        for (size_t b = 0; b < t_bytes; ++b) {
            fx.raw_file[old_sz + b] = (uint8_t) (((size_t) (i + 1) * 31 + b * 17 + (b >> 8)) & 0xFFu);
        }
        file_off += t_bytes;

        const int32_t n_cold = std::max<int32_t>(0, n_expert - n_hot);
        for (int dev = 0; dev < 2; ++dev) {
            fx.hot_banks[(size_t) i][(size_t) dev].assign((size_t) std::max<int32_t>(1, n_hot) * ti.shard_bytes[dev], 0);
            fx.cold_pools[(size_t) i][(size_t) dev].assign((size_t) n_cold * ti.shard_bytes[dev], 0);
            ti.cold_shard[dev] = n_cold > 0 ? fx.cold_pools[(size_t) i][(size_t) dev].data() : nullptr;
        }
    }

    size_t write_len = fx.raw_file.size();
    if (truncate_last_tensor && write_len > 128) {
        write_len -= 128;
    }
    int fd = ::open(fx.path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
    if (fd < 0) {
        throw std::runtime_error("open temp fixture failed");
    }
    size_t written = 0;
    while (written < write_len) {
        const ssize_t w = ::write(fd, fx.raw_file.data() + written, write_len - written);
        if (w <= 0) {
            ::close(fd);
            throw std::runtime_error("write temp fixture failed");
        }
        written += (size_t) w;
    }
    ::close(fd);
    return fx;
}

void verify_weight_parity(const synthetic_fixture & fx, int32_t n_hot, const std::string & label) {
    for (size_t idx = 0; idx < fx.tensors.size(); ++idx) {
        const tensor_info & ti = fx.tensors[idx];
        const uint8_t * raw_t = fx.raw_file.data() + ti.file_offs;
        for (int32_t e = 0; e < ti.n_expert; ++e) {
            std::vector<uint8_t> exp0(ti.shard_bytes[0], 0);
            std::vector<uint8_t> exp1(ti.shard_bytes[1], 0);
            shard_hot_chunk(ti, raw_t + (size_t) e * ti.full_expert_bytes, 1, exp0.data(), exp1.data());
            if (e < n_hot) {
                const uint8_t * got0 = fx.hot_banks[idx][0].data() + (size_t) e * ti.shard_bytes[0];
                const uint8_t * got1 = fx.hot_banks[idx][1].data() + (size_t) e * ti.shard_bytes[1];
                check(std::memcmp(got0, exp0.data(), ti.shard_bytes[0]) == 0,
                      label + " hot dev0 parity mismatch tensor=" + std::to_string(idx) + " e=" + std::to_string(e));
                check(std::memcmp(got1, exp1.data(), ti.shard_bytes[1]) == 0,
                      label + " hot dev1 parity mismatch tensor=" + std::to_string(idx) + " e=" + std::to_string(e));
            } else {
                const size_t ce = (size_t) (e - n_hot);
                const uint8_t * got0 = fx.cold_pools[idx][0].data() + ce * ti.shard_bytes[0];
                const uint8_t * got1 = fx.cold_pools[idx][1].data() + ce * ti.shard_bytes[1];
                check(std::memcmp(got0, exp0.data(), ti.shard_bytes[0]) == 0,
                      label + " cold dev0 parity mismatch tensor=" + std::to_string(idx) + " e=" + std::to_string(e));
                check(std::memcmp(got1, exp1.data(), ti.shard_bytes[1]) == 0,
                      label + " cold dev1 parity mismatch tensor=" + std::to_string(idx) + " e=" + std::to_string(e));
            }
        }
    }
}

boot_run_stats run_pipelined_boot(synthetic_fixture & fx, int32_t n_hot, int32_t step,
                                  int n_workers, int read_delay_us, int gpu_delay_us,
                                  int fail_gpu_dev = -1) {
    boot_run_stats stats;
    const auto t0 = std::chrono::steady_clock::now();
    try {
        std::vector<split_job> hot_jobs;
        std::vector<split_job> cold_jobs;
        uint64_t total_bytes = 0;
        for (size_t idx = 0; idx < fx.tensors.size(); ++idx) {
            const auto & ti = fx.tensors[idx];
            for (int32_t e_lo = 0; e_lo < ti.n_expert; e_lo += step) {
                const int32_t e_hi = std::min<int32_t>(e_lo + step, ti.n_expert);
                const split_job job{ (int32_t) idx, e_lo, e_hi };
                if (e_lo < n_hot) {
                    hot_jobs.push_back(job);
                } else {
                    cold_jobs.push_back(job);
                }
                total_bytes += (uint64_t) (e_hi - e_lo) * ti.full_expert_bytes;
            }
        }
        const std::vector<split_job> jobs = interleave_split_jobs(hot_jobs, cold_jobs);
        const bool has_hot = !hot_jobs.empty();

        std::atomic<size_t> next{0};
        std::atomic<uint64_t> done_bytes{0};
        std::atomic<int> next_pct{25};
        std::atomic<bool> stop{false};
        std::atomic<int> in_flight_gpus{0};
        std::atomic<int> max_in_flight_gpus{0};
        std::mutex eptr_mu;
        std::exception_ptr eptr;
        hot_upload_queue queue(has_hot ? T4X2_BOOT_STAGE_SLOTS : 0);
        stats.staging_slots_allocated = queue.slots.size();

        std::vector<std::thread> uploaders;
        if (has_hot) {
            for (int dev = 0; dev < 2; ++dev) {
                uploaders.emplace_back([&, dev]() {
                    try {
                        size_t slot_id = 0;
                        while (queue.pop_dev(dev, slot_id)) {
                            struct releaser {
                                hot_upload_queue * q;
                                size_t id;
                                ~releaser() { q->release_dev(id); }
                            } rel{ &queue, slot_id };

                            const int cur = in_flight_gpus.fetch_add(1, std::memory_order_relaxed) + 1;
                            int prev = max_in_flight_gpus.load(std::memory_order_relaxed);
                            while (cur > prev && !max_in_flight_gpus.compare_exchange_weak(prev, cur)) {}

                            if (fail_gpu_dev == dev) {
                                in_flight_gpus.fetch_sub(1, std::memory_order_relaxed);
                                throw std::runtime_error("simulated CUDA H2D error on dev " + std::to_string(dev));
                            }
                            if (gpu_delay_us > 0) {
                                std::this_thread::sleep_for(std::chrono::microseconds(gpu_delay_us));
                            }
                            const auto & slot = queue.slots[slot_id];
                            const auto & ti = fx.tensors[(size_t) slot.ti];
                            const size_t dst_off = (size_t) slot.e_lo * ti.shard_bytes[dev];
                            const size_t nbytes = (size_t) (slot.e_hi - slot.e_lo) * ti.shard_bytes[dev];
                            std::memcpy(fx.hot_banks[(size_t) slot.ti][(size_t) dev].data() + dst_off,
                                        slot.dev_buf[dev].data(), nbytes);
                            in_flight_gpus.fetch_sub(1, std::memory_order_relaxed);
                        }
                    } catch (...) {
                        {
                            std::lock_guard<std::mutex> lk(eptr_mu);
                            if (eptr == nullptr) eptr = std::current_exception();
                        }
                        stop.store(true, std::memory_order_relaxed);
                        queue.abort();
                    }
                });
            }
        }

        std::vector<std::thread> workers;
        for (int w = 0; w < n_workers; ++w) {
            workers.emplace_back([&]() {
                std::vector<uint8_t> buf;
                std::unordered_map<std::string, int> fds;
                try {
                    for (;;) {
                        if (stop.load(std::memory_order_relaxed)) break;
                        const size_t ji = next.fetch_add(1);
                        if (ji >= jobs.size()) break;
                        const split_job & j = jobs[ji];
                        const tensor_info & ti = fx.tensors[(size_t) j.ti];
                        int fd = -1;
                        auto it = fds.find(ti.path);
                        if (it == fds.end()) {
                            fd = ::open(ti.path.c_str(), O_RDONLY);
                            if (fd < 0) throw std::runtime_error("open failed");
                            fds.emplace(ti.path, fd);
                        } else {
                            fd = it->second;
                        }
                        const size_t len = (size_t) (j.e_hi - j.e_lo) * ti.full_expert_bytes;
                        if (buf.size() < len) buf.resize(len);
                        const size_t base_off = ti.file_offs + (size_t) j.e_lo * ti.full_expert_bytes;
                        size_t got = 0;
                        while (got < len) {
                            const ssize_t r = ::pread(fd, buf.data() + got, len - got, (off_t) (base_off + got));
                            if (r < 0) {
                                if (errno == EINTR) continue;
                                throw std::runtime_error("pread failed");
                            }
                            if (r == 0) {
                                throw std::runtime_error("short read on " + ti.path);
                            }
                            got += (size_t) r;
                        }
                        if (read_delay_us > 0) {
                            std::this_thread::sleep_for(std::chrono::microseconds(read_delay_us));
                        }
                        const int32_t hot_hi = std::min(j.e_hi, n_hot);
                        if (j.e_lo < hot_hi) {
                            size_t slot_id = 0;
                            if (!queue.acquire_slot(slot_id)) break;
                            auto & slot = queue.slots[slot_id];
                            const int32_t n_hot_exp = hot_hi - j.e_lo;
                            slot.dev_buf[0].resize((size_t) n_hot_exp * ti.shard_bytes[0]);
                            slot.dev_buf[1].resize((size_t) n_hot_exp * ti.shard_bytes[1]);
                            shard_hot_chunk(ti, buf.data(), n_hot_exp, slot.dev_buf[0].data(), slot.dev_buf[1].data());
                            slot.ti = j.ti;
                            slot.e_lo = j.e_lo;
                            slot.e_hi = hot_hi;
                            queue.enqueue_slot(slot_id);
                        }
                        const int32_t cold_lo = std::max(j.e_lo, n_hot);
                        if (cold_lo < j.e_hi) {
                            scatter_split_chunk(ti, (size_t) cold_lo * ti.full_expert_bytes,
                                                buf.data() + (size_t) (cold_lo - j.e_lo) * ti.full_expert_bytes,
                                                (size_t) (j.e_hi - cold_lo) * ti.full_expert_bytes, n_hot);
                        }
                        const uint64_t done_b = done_bytes.fetch_add(len, std::memory_order_relaxed) + len;
                        if (total_bytes > 0) {
                            const int pct = (int) (100ull * done_b / total_bytes);
                            int want = next_pct.load(std::memory_order_relaxed);
                            while (want <= pct && want <= 100) {
                                if (next_pct.compare_exchange_strong(want, want + 25 > 100 ? 101 : want + 25)) {
                                    const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                                    stats.pct_elapsed_s[(want / 25) - 1] = el;
                                    want = next_pct.load(std::memory_order_relaxed);
                                }
                            }
                        }
                    }
                } catch (...) {
                    {
                        std::lock_guard<std::mutex> lk(eptr_mu);
                        if (eptr == nullptr) eptr = std::current_exception();
                    }
                    stop.store(true, std::memory_order_relaxed);
                    queue.abort();
                }
                for (auto & kv : fds) ::close(kv.second);
            });
        }
        for (auto & t : workers) t.join();
        queue.mark_producers_done();
        for (auto & t : uploaders) t.join();
        stats.max_in_flight_gpus = max_in_flight_gpus.load();
        if (eptr != nullptr) {
            std::rethrow_exception(eptr);
        }
    } catch (const std::exception &) {
        stats.cleanup_ran = true;
        throw;
    }
    stats.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return stats;
}

// Legacy serialized baseline (expert-0-first ordering + single upload_mu held across both GPUs).
boot_run_stats run_serialized_baseline(synthetic_fixture & fx, int32_t n_hot, int32_t step,
                                       int n_workers, int read_delay_us, int gpu_delay_us) {
    boot_run_stats stats;
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<split_job> jobs;
    uint64_t total_bytes = 0;
    for (size_t idx = 0; idx < fx.tensors.size(); ++idx) {
        const auto & ti = fx.tensors[idx];
        for (int32_t e_lo = 0; e_lo < ti.n_expert; e_lo += step) {
            const int32_t e_hi = std::min<int32_t>(e_lo + step, ti.n_expert);
            jobs.push_back({ (int32_t) idx, e_lo, e_hi });
            total_bytes += (uint64_t) (e_hi - e_lo) * ti.full_expert_bytes;
        }
    }
    std::atomic<size_t> next{0};
    std::atomic<uint64_t> done_bytes{0};
    std::atomic<int> next_pct{25};
    std::mutex upload_mu;
    std::vector<std::thread> workers;
    for (int w = 0; w < n_workers; ++w) {
        workers.emplace_back([&]() {
            std::vector<uint8_t> buf;
            std::vector<uint8_t> d0, d1;
            int fd = ::open(fx.path.c_str(), O_RDONLY);
            for (;;) {
                const size_t ji = next.fetch_add(1);
                if (ji >= jobs.size()) break;
                const split_job & j = jobs[ji];
                const tensor_info & ti = fx.tensors[(size_t) j.ti];
                const size_t len = (size_t) (j.e_hi - j.e_lo) * ti.full_expert_bytes;
                if (buf.size() < len) buf.resize(len);
                const size_t base_off = ti.file_offs + (size_t) j.e_lo * ti.full_expert_bytes;
                (void) ::pread(fd, buf.data(), len, (off_t) base_off);
                if (read_delay_us > 0) {
                    std::this_thread::sleep_for(std::chrono::microseconds(read_delay_us));
                }
                const int32_t hot_hi = std::min(j.e_hi, n_hot);
                if (j.e_lo < hot_hi) {
                    std::lock_guard<std::mutex> lk(upload_mu);
                    const int32_t n_hot_exp = hot_hi - j.e_lo;
                    d0.resize((size_t) n_hot_exp * ti.shard_bytes[0]);
                    d1.resize((size_t) n_hot_exp * ti.shard_bytes[1]);
                    shard_hot_chunk(ti, buf.data(), n_hot_exp, d0.data(), d1.data());
                    for (int dev = 0; dev < 2; ++dev) {
                        if (gpu_delay_us > 0) {
                            std::this_thread::sleep_for(std::chrono::microseconds(gpu_delay_us));
                        }
                        const size_t dst_off = (size_t) j.e_lo * ti.shard_bytes[dev];
                        const size_t nbytes = (size_t) n_hot_exp * ti.shard_bytes[dev];
                        std::memcpy(fx.hot_banks[(size_t) j.ti][(size_t) dev].data() + dst_off,
                                    (dev == 0 ? d0.data() : d1.data()), nbytes);
                    }
                }
                const int32_t cold_lo = std::max(j.e_lo, n_hot);
                if (cold_lo < j.e_hi) {
                    scatter_split_chunk(ti, (size_t) cold_lo * ti.full_expert_bytes,
                                        buf.data() + (size_t) (cold_lo - j.e_lo) * ti.full_expert_bytes,
                                        (size_t) (j.e_hi - cold_lo) * ti.full_expert_bytes, n_hot);
                }
                const uint64_t done_b = done_bytes.fetch_add(len, std::memory_order_relaxed) + len;
                if (total_bytes > 0) {
                    const int pct = (int) (100ull * done_b / total_bytes);
                    int want = next_pct.load(std::memory_order_relaxed);
                    while (want <= pct && want <= 100) {
                        if (next_pct.compare_exchange_strong(want, want + 25 > 100 ? 101 : want + 25)) {
                            const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                            stats.pct_elapsed_s[(want / 25) - 1] = el;
                            want = next_pct.load(std::memory_order_relaxed);
                        }
                    }
                }
            }
            if (fd >= 0) ::close(fd);
        });
    }
    for (auto & t : workers) t.join();
    stats.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return stats;
}

void test_interleaving() {
    std::vector<split_job> hot = { {0, 0, 4}, {0, 4, 8}, {1, 0, 4}, {1, 4, 8} };
    std::vector<split_job> cold = { {0, 8, 12}, {0, 12, 16}, {1, 8, 12}, {1, 12, 16} };
    auto mixed = interleave_split_jobs(hot, cold);
    check(mixed.size() == 8, "interleave preserves total count");
    check(mixed[0].e_lo < 8 && mixed[1].e_lo >= 8, "interleave starts hot then cold");
    check(mixed[2].e_lo < 8 && mixed[3].e_lo >= 8, "interleave alternates evenly");
}

void test_hot_cold_boundary_parity() {
    // 1. Hot-only (n_hot == n_expert)
    {
        auto fx = make_fixture("hot_only", 4, 12, 12);
        auto st = run_pipelined_boot(fx, 12, 4, 8, 0, 0);
        check(st.staging_slots_allocated == T4X2_BOOT_STAGE_SLOTS, "hot-only allocates bounded 8 slots");
        verify_weight_parity(fx, 12, "hot_only");
    }
    // 2. Cold-only (n_hot == 0)
    {
        auto fx = make_fixture("cold_only", 4, 12, 0);
        auto st = run_pipelined_boot(fx, 0, 4, 8, 0, 0);
        check(st.staging_slots_allocated == 0, "cold-only allocates 0 staging slots");
        verify_weight_parity(fx, 0, "cold_only");
    }
    // 3. Boundary chunk straddling n_hot (step=4, n_hot=6 -> [4,8) has hot [4,6) and cold [6,8))
    {
        auto fx = make_fixture("boundary", 4, 12, 6);
        auto st = run_pipelined_boot(fx, 6, 4, 8, 0, 0);
        check(st.staging_slots_allocated <= 8, "boundary staging slots bounded <= 8");
        verify_weight_parity(fx, 6, "boundary");
    }
}

void test_error_shutdown_paths() {
    // 1. pread short-read error must wake all readers & uploaders without deadlock and run cleanup.
    {
        auto fx = make_fixture("pread_err", 4, 12, 6, /*truncate_last_tensor=*/true);
        bool caught = false;
        try {
            (void) run_pipelined_boot(fx, 6, 4, 16, 0, 200);
        } catch (const std::exception & ex) {
            caught = std::string(ex.what()).find("short read") != std::string::npos;
        }
        check(caught, "pread short-read propagates cleanly without deadlock");
    }
    // 2. GPU uploader error must wake all blocked readers & peer uploader without deadlock.
    {
        auto fx = make_fixture("gpu_err", 4, 16, 16, false);
        bool caught = false;
        try {
            (void) run_pipelined_boot(fx, 16, 2, 16, 0, 100, /*fail_gpu_dev=*/1);
        } catch (const std::exception & ex) {
            caught = std::string(ex.what()).find("simulated CUDA H2D error") != std::string::npos;
        }
        check(caught, "uploader error propagates cleanly without deadlock");
    }
}

void test_dual_gpu_concurrency_and_benchmark() {
    // Regression check: fail if uploads serialize on one global lock.
    // 16 hot jobs + 16 cold jobs, 8 readers, 500 us read delay, 3000 us per-GPU H2D delay.
    auto fx_before = make_fixture("bench_before", 4, 16, 8);
    auto before = run_serialized_baseline(fx_before, 8, 2, 8, 500, 3000);
    verify_weight_parity(fx_before, 8, "bench_before");

    auto fx_after = make_fixture("bench_after", 4, 16, 8);
    auto after = run_pipelined_boot(fx_after, 8, 2, 8, 500, 3000);
    verify_weight_parity(fx_after, 8, "bench_after");

    std::printf(
        "T4X2_BOOT_BENCH_SIMULATED before_fx_boot_ms=%.1f before_pct=[%.3f,%.3f,%.3f,%.3f] "
        "after_fx_boot_ms=%.1f after_pct=[%.3f,%.3f,%.3f,%.3f] max_in_flight_gpus=%d\n",
        before.total_ms,
        before.pct_elapsed_s[0], before.pct_elapsed_s[1], before.pct_elapsed_s[2], before.pct_elapsed_s[3],
        after.total_ms,
        after.pct_elapsed_s[0], after.pct_elapsed_s[1], after.pct_elapsed_s[2], after.pct_elapsed_s[3],
        after.max_in_flight_gpus);

    check(after.max_in_flight_gpus == 2,
          "dual-GPU uploaders must overlap concurrently (max_in_flight_gpus == 2)");
    check(after.total_ms < before.total_ms * 0.75,
          "dual-GPU pipelined boot must beat serialized single-lock baseline by >25%");
}

} // namespace

int main() {
    test_interleaving();
    test_hot_cold_boundary_parity();
    test_error_shutdown_paths();
    test_dual_gpu_concurrency_and_benchmark();
    if (g_failures > 0) {
        std::cerr << "test_boot_pipeline: " << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "test_boot_pipeline: ALL PASSED\n";
    return 0;
}
