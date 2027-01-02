// L1 no-mmap loader gate:
//   N=32 separate open() fds, range-sharded pread() into posix_memalign(4096)
//   anonymous buffers, per-chunk posix_fadvise(DONTNEED).
// Streams a 4 GiB slice and (optionally) the full GGUF size while sampling
// /sys/fs/cgroup/memory.{current,peak} and memory.events.
//
// Emits a single JSON object to stdout; progress/diagnostics go to stderr.
// No secrets are read or emitted.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
constexpr uint64_t kMiB = 1024ULL * 1024ULL;

struct CgroupSnap {
  bool has_cgroup = false;
  uint64_t memory_max = 0;
  uint64_t memory_current = 0;
  uint64_t memory_peak = 0;
  std::map<std::string, uint64_t> events;
  uint64_t vm_hwm_bytes = 0;
  uint64_t meminfo_cached_bytes = 0;
  uint64_t meminfo_available_bytes = 0;
};

bool read_u64_file(const char *path, uint64_t *out) {
  std::ifstream f(path);
  if (!f) return false;
  std::string s;
  if (!std::getline(f, s)) return false;
  if (s == "max") return false;
  char *end = nullptr;
  errno = 0;
  unsigned long long v = std::strtoull(s.c_str(), &end, 10);
  if (errno != 0 || end == s.c_str()) return false;
  *out = static_cast<uint64_t>(v);
  return true;
}

void read_events(CgroupSnap *s) {
  std::ifstream f("/sys/fs/cgroup/memory.events");
  if (!f) return;
  std::string k;
  uint64_t v = 0;
  while (f >> k >> v) s->events[k] = v;
}

uint64_t read_meminfo_field(const char *key) {
  std::ifstream f("/proc/meminfo");
  if (!f) return 0;
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind(key, 0) == 0) {
      // "<key>: <value> kB"
      const char *p = line.c_str() + std::strlen(key);
      while (*p == ':' || *p == ' ') ++p;
      uint64_t kb = std::strtoull(p, nullptr, 10);
      return kb * 1024ULL;
    }
  }
  return 0;
}

CgroupSnap snap_cgroup() {
  CgroupSnap s;
  s.has_cgroup = read_u64_file("/sys/fs/cgroup/memory.current", &s.memory_current);
  if (s.has_cgroup) {
    read_u64_file("/sys/fs/cgroup/memory.max", &s.memory_max);
    read_u64_file("/sys/fs/cgroup/memory.peak", &s.memory_peak);
    read_events(&s);
  }
  // Fallback / supplemental process + page-cache counters.
  std::ifstream sf("/proc/self/status");
  std::string line;
  while (std::getline(sf, line)) {
    if (line.rfind("VmHWM:", 0) == 0) {
      const char *p = line.c_str() + 6;
      while (*p == ' ' || *p == '\t') ++p;
      s.vm_hwm_bytes = std::strtoull(p, nullptr, 10) * 1024ULL;
    }
  }
  s.meminfo_cached_bytes = read_meminfo_field("Cached");
  s.meminfo_available_bytes = read_meminfo_field("MemAvailable");
  return s;
}

std::string json_escape(const std::string &in) {
  std::ostringstream o;
  for (char c : in) {
    switch (c) {
      case '"': o << "\\\""; break;
      case '\\': o << "\\\\"; break;
      case '\n': o << "\\n"; break;
      case '\r': o << "\\r"; break;
      case '\t': o << "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          o << "\\u" << std::hex << std::setw(4) << std::setfill('0')
            << static_cast<int>(static_cast<unsigned char>(c)) << std::dec;
        } else {
          o << c;
        }
    }
  }
  return o.str();
}

struct Monitor {
  std::atomic<bool> stop{false};
  std::atomic<uint64_t> peak_current{0};
  std::atomic<uint64_t> samples{0};
  std::thread th;
  bool use_cgroup = false;
  uint64_t baseline_cached = 0;
  std::atomic<uint64_t> peak_cached{0};

  void start(bool cg, uint64_t base_cached) {
    use_cgroup = cg;
    baseline_cached = base_cached;
    peak_cached.store(0);
    peak_current.store(0);
    stop.store(false);
    samples.store(0);
    th = std::thread([this]() {
      while (!stop.load(std::memory_order_relaxed)) {
        if (use_cgroup) {
          uint64_t v = 0;
          if (read_u64_file("/sys/fs/cgroup/memory.current", &v)) {
            uint64_t prev = peak_current.load(std::memory_order_relaxed);
            while (v > prev &&
                   !peak_current.compare_exchange_weak(prev, v,
                                                       std::memory_order_relaxed)) {
            }
          }
        } else {
          uint64_t v = read_meminfo_field("Cached");
          uint64_t prev = peak_cached.load(std::memory_order_relaxed);
          while (v > prev && !peak_cached.compare_exchange_weak(prev, v)) {
          }
        }
        samples.fetch_add(1, std::memory_order_relaxed);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
    });
  }
  void finish() {
    stop.store(true);
    if (th.joinable()) th.join();
  }
};

struct PhaseResult {
  bool ok = false;
  std::string phase;
  uint64_t bytes = 0;
  uint64_t workers = 0;
  uint64_t chunk_bytes = 0;
  uint64_t file_offset = 0;
  uint64_t worker_anon_bytes = 0;
  double elapsed_s = 0.0;
  double throughput_mib_s = 0.0;
  uint64_t baseline_current = 0;
  uint64_t baseline_peak = 0;
  uint64_t baseline_cached = 0;
  uint64_t observed_peak_current = 0;
  uint64_t observed_peak_delta = 0;
  uint64_t observed_peak_cached = 0;
  uint64_t cgroup_peak_before = 0;
  uint64_t cgroup_peak_after = 0;
  uint64_t oom_kill_before = 0;
  uint64_t oom_kill_after = 0;
  uint64_t read_errors = 0;
  uint64_t fadvise_errors = 0;
  uint64_t checksum = 0;
  double open_alloc_s = 0.0;
  std::vector<uint64_t> per_worker_bytes;
};

struct Worker {
  int fd = -1;
  uint64_t start = 0;
  uint64_t end = 0;
  uint8_t *buf = nullptr;
  uint64_t checksum = 0;
  uint64_t bytes_read = 0;
  uint64_t errors = 0;
  uint64_t fadvise_errors = 0;
  bool ok = false;
};

PhaseResult run_phase(const std::string &phase_name, const std::string &path,
                      uint64_t file_offset, uint64_t total_bytes, int workers,
                      uint64_t chunk_bytes, bool check_bounds) {
  PhaseResult r;
  r.phase = phase_name;
  r.bytes = total_bytes;
  r.workers = static_cast<uint64_t>(workers);
  r.chunk_bytes = chunk_bytes;
  r.file_offset = file_offset;
  r.worker_anon_bytes = static_cast<uint64_t>(workers) * chunk_bytes;

  CgroupSnap before = snap_cgroup();
  r.baseline_current = before.memory_current;
  r.baseline_peak = before.memory_peak;
  r.baseline_cached = before.meminfo_cached_bytes;
  r.cgroup_peak_before = before.memory_peak;
  r.oom_kill_before = before.events.count("oom_kill") ? before.events["oom_kill"] : 0;

  const uint64_t chunk_aligned =
      ((total_bytes + chunk_bytes - 1) / chunk_bytes) * chunk_bytes;
  uint64_t chunks_total = (total_bytes + chunk_bytes - 1) / chunk_bytes;
  uint64_t chunks_per_worker = (chunks_total + workers - 1) / workers;

  std::vector<Worker> ws(static_cast<size_t>(workers));
  std::atomic<int> ready{0};
  std::atomic<int> go{0};
  std::atomic<bool> abort{false};

  auto t_alloc0 = std::chrono::steady_clock::now();
  for (int w = 0; w < workers; ++w) {
    uint64_t c0 = static_cast<uint64_t>(w) * chunks_per_worker;
    uint64_t c1 = std::min<uint64_t>(chunks_total, c0 + chunks_per_worker);
    uint64_t b0 = std::min<uint64_t>(total_bytes, c0 * chunk_bytes);
    uint64_t b1 = std::min<uint64_t>(total_bytes, c1 * chunk_bytes);
    Worker &wk = ws[static_cast<size_t>(w)];
    wk.start = file_offset + b0;
    wk.end = file_offset + b1;
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
      std::fprintf(stderr, "[gate] open failed for worker %d: %s\n", w,
                   std::strerror(errno));
      r.ok = false;
      return r;
    }
    wk.fd = fd;
    // Disable kernel readahead so per-chunk DONTNEED accounts for every byte
    // pulled into page cache by this fd.
    (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
    void *p = nullptr;
    if (posix_memalign(&p, 4096, static_cast<size_t>(chunk_bytes)) != 0 || !p) {
      std::fprintf(stderr, "[gate] posix_memalign failed for worker %d\n", w);
      ::close(fd);
      r.ok = false;
      return r;
    }
    // Touch pages so the buffer is resident anonymous RAM, accounted up-front.
    std::memset(p, 0, static_cast<size_t>(chunk_bytes));
    wk.buf = static_cast<uint8_t *>(p);
  }
  auto t_alloc1 = std::chrono::steady_clock::now();
  r.open_alloc_s = std::chrono::duration<double>(t_alloc1 - t_alloc0).count();

  Monitor mon;
  mon.start(before.has_cgroup, before.meminfo_cached_bytes);

  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(workers));
  for (int w = 0; w < workers; ++w) {
    threads.emplace_back([&, w]() {
      Worker &wk = ws[static_cast<size_t>(w)];
      ready.fetch_add(1, std::memory_order_release);
      while (go.load(std::memory_order_acquire) == 0) {
        std::this_thread::yield();
      }
      uint64_t off = wk.start;
      while (off < wk.end && !abort.load(std::memory_order_relaxed)) {
        uint64_t len = std::min<uint64_t>(chunk_bytes, wk.end - off);
        uint64_t got = 0;
        while (got < len) {
          ssize_t n = ::pread(wk.fd, wk.buf + got, len - got,
                              static_cast<off_t>(off + got));
          if (n < 0) {
            if (errno == EINTR) continue;
            wk.errors++;
            abort.store(true, std::memory_order_relaxed);
            break;
          }
          if (n == 0) {
            wk.errors++;
            abort.store(true, std::memory_order_relaxed);
            break;
          }
          got += static_cast<uint64_t>(n);
        }
        if (got == 0) break;
        // Touch the anonymous buffer (cheap FNV-ish word mix), then release
        // the file page-cache pages for this exact chunk.
        const uint64_t *p = reinterpret_cast<const uint64_t *>(wk.buf);
        size_t nwords = static_cast<size_t>(got / sizeof(uint64_t));
        uint64_t h = wk.checksum;
        for (size_t i = 0; i < nwords; i += 64) {
          h ^= p[i] + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        wk.checksum = h;
        wk.bytes_read += got;
        // Per-chunk DONTNEED on the worker's own fd.
        int fr = ::posix_fadvise(wk.fd, static_cast<off_t>(off),
                                 static_cast<off_t>(got), POSIX_FADV_DONTNEED);
        if (fr != 0) wk.fadvise_errors++;
        // Also drop any speculative/readahead pages this worker pulled ahead
        // of the current chunk so they cannot silently accumulate.
        if (off + got < wk.end) {
          (void)::posix_fadvise(
              wk.fd, static_cast<off_t>(off + got),
              static_cast<off_t>(wk.end - (off + got)), POSIX_FADV_DONTNEED);
        }
        off += got;
      }
      ::close(wk.fd);
      wk.fd = -1;
      wk.ok = (wk.errors == 0);
    });
  }

  while (ready.load(std::memory_order_acquire) < workers) {
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
  auto t0 = std::chrono::steady_clock::now();
  go.store(1, std::memory_order_release);
  for (auto &t : threads) t.join();
  auto t1 = std::chrono::steady_clock::now();
  mon.finish();

  for (auto &wk : ws) {
    if (wk.buf) {
      std::free(wk.buf);
      wk.buf = nullptr;
    }
  }

  CgroupSnap after = snap_cgroup();
  r.elapsed_s = std::chrono::duration<double>(t1 - t0).count();
  r.throughput_mib_s =
      r.elapsed_s > 0.0
          ? (static_cast<double>(total_bytes) / (1024.0 * 1024.0)) / r.elapsed_s
          : 0.0;
  r.observed_peak_current = mon.peak_current.load();
  if (before.has_cgroup && r.observed_peak_current > 0 &&
      r.observed_peak_current > before.memory_current) {
    r.observed_peak_delta = r.observed_peak_current - before.memory_current;
  }
  r.observed_peak_cached = mon.peak_cached.load();
  r.cgroup_peak_after = after.memory_peak;
  r.oom_kill_after = after.events.count("oom_kill") ? after.events["oom_kill"] : 0;
  uint64_t total_read = 0, total_err = 0, total_fadv_err = 0, cks = 0;
  r.per_worker_bytes.reserve(ws.size());
  for (auto &wk : ws) {
    total_read += wk.bytes_read;
    total_err += wk.errors;
    total_fadv_err += wk.fadvise_errors;
    cks ^= wk.checksum;
    r.per_worker_bytes.push_back(wk.bytes_read);
  }
  r.read_errors = total_err;
  r.fadvise_errors = total_fadv_err;
  r.checksum = cks;
  r.ok = (total_err == 0) && (total_fadv_err == 0) && (total_read == total_bytes);
  if (check_bounds && total_bytes > chunk_aligned) r.ok = false;
  std::fprintf(
      stderr,
      "[gate] phase=%s bytes=%" PRIu64 " workers=%d chunk=%" PRIu64
      " elapsed=%.3fs throughput=%.1f MiB/s observed_peak_delta=%" PRIu64
      " B cgroup_peak_delta=%" PRId64 " B oom_kill_delta=%" PRIu64 "\n",
      phase_name.c_str(), total_bytes, workers, chunk_bytes, r.elapsed_s,
      r.throughput_mib_s, r.observed_peak_delta,
      static_cast<int64_t>(r.cgroup_peak_after) -
          static_cast<int64_t>(r.cgroup_peak_before),
      r.oom_kill_after - r.oom_kill_before);
  return r;
}

std::string now_utc() {
  std::time_t t = std::time(nullptr);
  std::tm tm{};
  gmtime_r(&t, &tm);
  char buf[32];
  std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm);
  return std::string(buf);
}

}  // namespace

int main(int argc, char **argv) {
  std::string path;
  uint64_t slice_bytes = 4ULL * kGiB;
  int workers = 32;
  uint64_t chunk_bytes = 4ULL * kMiB;
  bool do_slice = true;
  bool do_full = true;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&](const char *flag) -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", flag);
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--path") {
      path = next("--path");
    } else if (a == "--slice-bytes") {
      slice_bytes = std::strtoull(next("--slice-bytes").c_str(), nullptr, 10);
    } else if (a == "--workers") {
      workers = std::atoi(next("--workers").c_str());
    } else if (a == "--chunk-bytes") {
      chunk_bytes = std::strtoull(next("--chunk-bytes").c_str(), nullptr, 10);
    } else if (a == "--mode") {
      std::string m = next("--mode");
      if (m == "slice") {
        do_slice = true;
        do_full = false;
      } else if (m == "full") {
        do_slice = false;
        do_full = true;
      } else if (m == "both") {
        do_slice = true;
        do_full = true;
      } else {
        std::fprintf(stderr, "unknown mode %s\n", m.c_str());
        return 2;
      }
    } else if (a == "--help" || a == "-h") {
      std::printf(
          "usage: %s --path FILE [--slice-bytes N] [--workers 32] "
          "[--chunk-bytes N] [--mode both|slice|full]\n",
          argv[0]);
      return 0;
    } else {
      std::fprintf(stderr, "unknown arg %s\n", a.c_str());
      return 2;
    }
  }
  if (path.empty()) {
    std::fprintf(stderr, "missing required --path FILE\n");
    return 2;
  }
  if (workers < 1 || workers > 128) {
    std::fprintf(stderr, "workers out of range\n");
    return 2;
  }
  if (chunk_bytes < 4096 || (chunk_bytes % 4096) != 0) {
    std::fprintf(stderr, "chunk-bytes must be 4096-aligned\n");
    return 2;
  }

  int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    std::fprintf(stderr, "cannot open %s: %s\n", path.c_str(),
                 std::strerror(errno));
    return 1;
  }
  off_t fsz = ::lseek(fd, 0, SEEK_END);
  ::close(fd);
  if (fsz <= 0) {
    std::fprintf(stderr, "cannot determine size of %s\n", path.c_str());
    return 1;
  }
  uint64_t file_size = static_cast<uint64_t>(fsz);

  CgroupSnap snap0 = snap_cgroup();
  std::fprintf(stderr,
               "[gate] path=%s size=%" PRIu64 " (%.2f GiB) cgroup=%s "
               "current=%" PRIu64 " peak=%" PRIu64 " oom_kill=%" PRIu64 "\n",
               path.c_str(), file_size,
               static_cast<double>(file_size) / (1024.0 * 1024.0 * 1024.0),
               snap0.has_cgroup ? "yes" : "no", snap0.memory_current,
               snap0.memory_peak,
               snap0.events.count("oom_kill") ? snap0.events["oom_kill"] : 0);

  bool all_pass = true;
  PhaseResult slice_res, full_res;
  if (do_slice) {
    uint64_t n = std::min<uint64_t>(slice_bytes, file_size);
    slice_res = run_phase("slice_4gib", path, 0, n, workers, chunk_bytes, true);
    if (!slice_res.ok) all_pass = false;
  }
  if (do_full) {
    full_res = run_phase("full_file", path, 0, file_size, workers, chunk_bytes,
                         true);
    if (!full_res.ok) all_pass = false;
  }

  CgroupSnap snap1 = snap_cgroup();
  uint64_t oom_before = snap0.events.count("oom_kill") ? snap0.events["oom_kill"] : 0;
  uint64_t oom_after = snap1.events.count("oom_kill") ? snap1.events["oom_kill"] : 0;
  if (snap1.has_cgroup && oom_after != oom_before) all_pass = false;

  // Gate math: accounted RAM = planned worker anonymous buffers (loader
  // accounted_ram) and the DONTNEED invariant is checked on the *incremental*
  // cgroup usage (observed memory.current peak minus baseline), because
  // /sys/fs/cgroup is mounted read-only here and memory.peak is a monotonic
  // boot-since high-water mark that may predate this process.
  const uint64_t slack = kGiB + kGiB / 2;  // +1.5 GiB
  auto phase_pass = [&](const PhaseResult &r) -> bool {
    if (!r.ok) return false;
    uint64_t limit = r.worker_anon_bytes + slack;
    bool inc_ok = r.observed_peak_delta <= limit;
    bool oom_ok = (r.oom_kill_after == r.oom_kill_before);
    bool peak_not_raised =
        (r.cgroup_peak_after <=
         std::max(r.cgroup_peak_before, r.baseline_current + limit));
    bool through_ok = r.throughput_mib_s > 1.0;
    return inc_ok && oom_ok && peak_not_raised && through_ok;
  };
  bool slice_pass = do_slice ? phase_pass(slice_res) : true;
  bool full_pass = do_full ? phase_pass(full_res) : true;
  all_pass = all_pass && slice_pass && full_pass;

  auto emit_phase = [&](std::ostream &o, const PhaseResult &r) {
    uint64_t limit = r.worker_anon_bytes + slack;
    o << "{";
    o << "\"phase\":\"" << json_escape(r.phase) << "\",";
    o << "\"ok\":" << (r.ok ? "true" : "false") << ",";
    o << "\"bytes\":" << r.bytes << ",";
    o << "\"workers\":" << r.workers << ",";
    o << "\"chunk_bytes\":" << r.chunk_bytes << ",";
    o << "\"file_offset\":" << r.file_offset << ",";
    o << "\"worker_anon_bytes\":" << r.worker_anon_bytes << ",";
    o << "\"open_alloc_s\":" << std::fixed << std::setprecision(6)
      << r.open_alloc_s << ",";
    o << "\"elapsed_s\":" << std::fixed << std::setprecision(6) << r.elapsed_s
      << ",";
    o << "\"throughput_mib_s\":" << std::fixed << std::setprecision(3)
      << r.throughput_mib_s << ",";
    o << "\"read_errors\":" << r.read_errors << ",";
    o << "\"fadvise_dontneed_errors\":" << r.fadvise_errors << ",";
    o << "\"checksum_xor\":" << r.checksum << ",";
    o << "\"baseline_current_bytes\":" << r.baseline_current << ",";
    o << "\"observed_peak_current_bytes\":" << r.observed_peak_current << ",";
    o << "\"observed_peak_delta_bytes\":" << r.observed_peak_delta << ",";
    o << "\"accounted_ram_bytes\":" << r.worker_anon_bytes << ",";
    o << "\"accounted_ram_plus_1p5gib_bytes\":" << limit << ",";
    o << "\"dontneed_peak_delta_within_accounted_plus_1p5gib\":"
      << ((r.observed_peak_delta <= limit) ? "true" : "false") << ",";
    o << "\"baseline_cached_bytes\":" << r.baseline_cached << ",";
    o << "\"observed_peak_cached_bytes\":" << r.observed_peak_cached << ",";
    o << "\"cgroup_peak_before_bytes\":" << r.cgroup_peak_before << ",";
    o << "\"cgroup_peak_after_bytes\":" << r.cgroup_peak_after << ",";
    o << "\"cgroup_peak_delta_bytes\":"
      << (static_cast<int64_t>(r.cgroup_peak_after) -
          static_cast<int64_t>(r.cgroup_peak_before))
      << ",";
    o << "\"oom_kill_before\":" << r.oom_kill_before << ",";
    o << "\"oom_kill_after\":" << r.oom_kill_after << ",";
    o << "\"gate_pass\":" << (phase_pass(r) ? "true" : "false");
    o << "}";
  };

  std::ostringstream o;
  o << "{";
  o << "\"gate\":\"l1_cgroup_no_mmap_gate\",";
  o << "\"timestamp_utc\":\"" << now_utc() << "\",";
  o << "\"path\":\"" << json_escape(path) << "\",";
  o << "\"file_size_bytes\":" << file_size << ",";
  o << "\"config\":{";
  o << "\"workers\":" << workers << ",";
  o << "\"chunk_bytes\":" << chunk_bytes << ",";
  o << "\"slice_bytes\":" << slice_bytes << ",";
  o << "\"mode\":\"" << (do_slice && do_full ? "both" : (do_slice ? "slice" : "full"))
    << "\",";
  o << "\"pread_separate_fds\":true,";
  o << "\"mmap_used\":false,";
  o << "\"posix_fadvise_random_per_fd\":true,";
  o << "\"posix_fadvise_dontneed_per_chunk\":true,";
  o << "\"posix_fadvise_dontneed_readahead_tail\":true";
  o << "},";
  o << "\"cgroup\":{";
  o << "\"available\":" << (snap0.has_cgroup ? "true" : "false") << ",";
  o << "\"memory_max_bytes\":" << snap0.memory_max << ",";
  o << "\"memory_current_before_bytes\":" << snap0.memory_current << ",";
  o << "\"memory_current_after_bytes\":" << snap1.memory_current << ",";
  o << "\"memory_peak_before_bytes\":" << snap0.memory_peak << ",";
  o << "\"memory_peak_after_bytes\":" << snap1.memory_peak << ",";
  o << "\"memory_peak_delta_bytes\":"
    << (static_cast<int64_t>(snap1.memory_peak) -
        static_cast<int64_t>(snap0.memory_peak))
    << ",";
  o << "\"memory_peak_is_preexisting_highwater\":"
    << ((snap0.memory_peak > snap0.memory_current) ? "true" : "false") << ",";
  o << "\"memory_events_before\":{";
  bool first = true;
  for (auto &kv : snap0.events) {
    if (!first) o << ",";
    first = false;
    o << "\"" << kv.first << "\":" << kv.second;
  }
  o << "},\"memory_events_after\":{";
  first = true;
  for (auto &kv : snap1.events) {
    if (!first) o << ",";
    first = false;
    o << "\"" << kv.first << "\":" << kv.second;
  }
  o << "},";
  o << "\"oom_kill_delta\":" << (oom_after - oom_before) << ",";
  o << "\"vm_hwm_bytes\":" << snap1.vm_hwm_bytes << ",";
  o << "\"meminfo_cached_before_bytes\":" << snap0.meminfo_cached_bytes << ",";
  o << "\"meminfo_cached_after_bytes\":" << snap1.meminfo_cached_bytes << ",";
  o << "\"meminfo_available_after_bytes\":" << snap1.meminfo_available_bytes;
  o << "},";
  o << "\"phases\":{";
  bool pfirst = true;
  if (do_slice) {
    o << "\"slice_4gib\":";
    emit_phase(o, slice_res);
    pfirst = false;
  }
  if (do_full) {
    if (!pfirst) o << ",";
    o << "\"full_file\":";
    emit_phase(o, full_res);
  }
  o << "},";
  o << "\"gate_checks\":{";
  o << "\"slice_gate_pass\":" << (do_slice ? (slice_pass ? "true" : "false") : "null")
    << ",";
  o << "\"full_file_gate_pass\":"
    << (do_full ? (full_pass ? "true" : "false") : "null") << ",";
  o << "\"oom_kill_zero\":" << (oom_after == oom_before ? "true" : "false")
    << ",";
  o << "\"all_streams_read_ok\":"
    << (((!do_slice || slice_res.ok) && (!do_full || full_res.ok)) ? "true"
                                                                : "false")
    << ",";
  const uint64_t worker_anon = static_cast<uint64_t>(workers) * chunk_bytes;
  bool peak_not_raised = (snap1.memory_peak <= snap0.memory_peak) ||
                         (snap1.memory_peak <=
                          snap0.memory_current + worker_anon + slack);
  if (!peak_not_raised) all_pass = false;
  o << "\"memory_peak_not_raised_beyond_preexisting\":"
    << (peak_not_raised ? "true" : "false");
  o << "},";
  o << "\"gate_pass\":" << (all_pass ? "true" : "false") << ",";
  o << "\"evidence_label\":\"MEASURED\",";
  o << "\"notes\":\"DONTNEED invariant checked on incremental cgroup "
       "memory.current peak vs accounted worker anonymous buffers + 1.5 GiB; "
       "cgroup mount is read-only so monotonic memory.peak may include a "
       "pre-existing high-water mark (reported before/after; must not rise "
       "beyond max(preexisting, accounted+1.5GiB)).\"";
  o << "}";
  std::cout << o.str() << std::endl;
  return all_pass ? 0 : 1;
}
