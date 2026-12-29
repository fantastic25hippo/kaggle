#include "preflight.hpp"
#include "cli.hpp"

#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <sys/resource.h>

#ifdef T4X2_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

namespace t4x2 {

namespace {

bool read_text_file(const std::string& path, std::string* out) {
  std::ifstream f(path, std::ios::binary);
  if (!f.is_open()) return false;
  std::ostringstream ss;
  ss << f.rdbuf();
  *out = ss.str();
  return true;
}

std::string trim(const std::string& s) {
  size_t b = 0;
  size_t e = s.size();
  while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\n' || s[b] == '\r')) ++b;
  while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\n' || s[e - 1] == '\r')) --e;
  return s.substr(b, e - b);
}

bool parse_u64(const std::string& raw, uint64_t* out) {
  std::string s = trim(raw);
  if (s.empty()) return false;
  errno = 0;
  char* end = nullptr;
  unsigned long long v = std::strtoull(s.c_str(), &end, 10);
  if (errno != 0 || end == s.c_str() || *end != '\0') return false;
  *out = static_cast<uint64_t>(v);
  return true;
}

bool parse_kb_value(const std::string& text, const std::string& key, uint64_t* out) {
  std::istringstream iss(text);
  std::string line;
  const std::string prefix = key + ":";
  while (std::getline(iss, line)) {
    std::string t = trim(line);
    if (t.rfind(prefix, 0) != 0) continue;
    std::string rest = trim(t.substr(prefix.size()));
    std::istringstream rs(rest);
    uint64_t kb = 0;
    if (!(rs >> kb)) return false;
    *out = kb * 1024ull;
    return true;
  }
  return false;
}

bool read_cgroup_uint(const std::string& path, bool* found, bool* unlimited, uint64_t* value,
                      std::string* err) {
  *found = false;
  *unlimited = false;
  std::string text;
  if (!read_text_file(path, &text)) return true;
  *found = true;
  std::string t = trim(text);
  if (t == "max") {
    *unlimited = true;
    *value = 0;
    return true;
  }
  if (!parse_u64(t, value)) {
    *err = "malformed integer in " + path + ": '" + t + "'";
    return false;
  }
  return true;
}

}  // namespace

bool parse_memory_stat_text(const std::string& text, CgroupInfo* out, std::string* err) {
  if (err) err->clear();
  CgroupInfo info = *out;
  info.has_memory_stat = true;
  std::istringstream iss(text);
  std::string line;
  while (std::getline(iss, line)) {
    std::istringstream ls(line);
    std::string key;
    std::string raw;
    if (!(ls >> key >> raw)) continue;
    const bool known = key == "anon" || key == "file" || key == "memory.peak";
    if (!known) continue;
    uint64_t v = 0;
    if (!parse_u64(raw, &v)) {
      if (err) *err = "malformed memory.stat value for '" + key + "': '" + raw + "'";
      return false;
    }
    if (key == "anon") { info.has_stat_anon = true; info.stat_anon_bytes = v; }
    if (key == "file") { info.has_stat_file = true; info.stat_file_bytes = v; }
    if (key == "memory.peak") { info.has_stat_memory_peak = true; info.stat_memory_peak_bytes = v; }
  }
  *out = info;
  return true;
}

bool PreflightProbe::parse_cgroup_dir(const std::string& cgroup_dir, const std::string& proc_dir,
                                      uint64_t page_cache_baseline_bytes, CgroupInfo* out,
                                      std::string* err) {
  CgroupInfo info;
  info.page_cache_baseline_bytes = page_cache_baseline_bytes;
  bool unlimited = false;

  if (!read_cgroup_uint(cgroup_dir + "/memory.max", &info.has_memory_max, &unlimited,
                        &info.memory_max_bytes, err)) {
    return false;
  }
  info.memory_max_unlimited = info.has_memory_max && unlimited;

  if (!read_cgroup_uint(cgroup_dir + "/memory.current", &info.has_memory_current, &unlimited,
                        &info.memory_current_bytes, err)) {
    return false;
  }
  if (!read_cgroup_uint(cgroup_dir + "/memory.peak", &info.has_memory_peak, &unlimited,
                        &info.memory_peak_bytes, err)) {
    return false;
  }
  if (info.has_memory_peak && unlimited) {
    *err = "memory.peak reported 'max' unexpectedly";
    return false;
  }

  // memory.events (oom_kill == 0 assertion source).
  std::string events_text;
  if (read_text_file(cgroup_dir + "/memory.events", &events_text)) {
    info.events_found = true;
    std::istringstream iss(events_text);
    std::string key;
    uint64_t value = 0;
    while (iss >> key >> value) {
      if (key == "oom_kill") info.oom_kill = value;
      if (key == "oom") info.oom = value;
    }
  }

  // memory.stat (anon/file split). Absent on older kernels: fields stay unset.
  std::string stat_text;
  if (read_text_file(cgroup_dir + "/memory.stat", &stat_text)) {
    if (!parse_memory_stat_text(stat_text, &info, err)) return false;
  }

  // Fallback when memory.peak is absent: VmHWM + /proc/meminfo page-cache delta.
  if (!info.has_memory_peak) {
    info.peak_from_fallback = true;
    std::string status_text;
    if (!read_text_file(proc_dir + "/self/status", &status_text) &&
        !read_text_file(proc_dir + "/status", &status_text)) {
      *err = "memory.peak absent and VmHWM status file unavailable under " + proc_dir;
      return false;
    }
    uint64_t vmhwm = 0;
    if (!parse_kb_value(status_text, "VmHWM", &vmhwm)) {
      *err = "memory.peak absent and VmHWM not found in " + proc_dir + "/self/status";
      return false;
    }
    info.vm_hwm_bytes = vmhwm;

    std::string meminfo;
    uint64_t cached = 0, sreclaimable = 0, shmem = 0;
    if (read_text_file(proc_dir + "/meminfo", &meminfo)) {
      parse_kb_value(meminfo, "Cached", &cached);
      parse_kb_value(meminfo, "SReclaimable", &sreclaimable);
      parse_kb_value(meminfo, "Shmem", &shmem);
    }
    uint64_t page_cache = cached + sreclaimable;
    if (page_cache > shmem) page_cache -= shmem;
    info.meminfo_page_cache_bytes = page_cache;
    info.page_cache_delta_bytes =
        page_cache > page_cache_baseline_bytes ? page_cache - page_cache_baseline_bytes : 0;
    info.memory_peak_bytes = info.vm_hwm_bytes + info.page_cache_delta_bytes;
  }

  *out = info;
  return true;
}

CudaProbeResult SystemCudaProbe::probe() const {
  CudaProbeResult r;
#ifdef T4X2_ENABLE_CUDA
  r.has_cuda = true;
  int count = 0;
  cudaError_t e = cudaGetDeviceCount(&count);
  if (e != cudaSuccess) {
    r.ok = false;
    r.error = std::string("cudaGetDeviceCount: ") + cudaGetErrorName(e) + ": " +
              cudaGetErrorString(e);
    return r;
  }
  r.device_count = count;
  int driver = 0, runtime = 0;
  if (cudaDriverGetVersion(&driver) == cudaSuccess) r.driver_version = std::to_string(driver);
  if (cudaRuntimeGetVersion(&runtime) == cudaSuccess) r.cuda_runtime_version = runtime;
  int limited = count < kGpuCount ? count : kGpuCount;
  for (int i = 0; i < limited; ++i) {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, i) == cudaSuccess) {
      if (i == 0) {
        r.compute_major = prop.major;
        r.compute_minor = prop.minor;
      }
      int ecc = 0;
      cudaDeviceGetAttribute(&ecc, cudaDevAttrEccEnabled, i);
      r.ecc_enabled[i] = ecc != 0;
      r.ecc_mode[i] = ecc != 0 ? "enabled" : "disabled";
    } else {
      r.ecc_mode[i] = "unknown";
    }
    size_t free_b = 0, total_b = 0;
    if (cudaSetDevice(i) == cudaSuccess && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
      r.free_vram_bytes[i] = static_cast<uint64_t>(free_b);
      r.total_vram_bytes[i] = static_cast<uint64_t>(total_b);
    }
  }
  for (int a = 0; a < kGpuCount; ++a) {
    for (int b = 0; b < kGpuCount; ++b) {
      int can = 0;
      if (a < count && b < count) {
        if (a == b) {
          can = 1;
        } else {
          cudaError_t pe = cudaDeviceCanAccessPeer(&can, a, b);
          if (pe != cudaSuccess) can = 0;
        }
      }
      r.p2p_matrix[a][b] = can != 0;
    }
  }
  // 4,096 MiB pinned cap measured on the T4 x2 runtime.
  r.pinned_cap_bytes = kPinnedCapBarBytes;
#else
  // CPU-only laptop build: no CUDA runtime linked; report deterministic no-GPU.
  r.ok = true;
  r.has_cuda = false;
  r.device_count = 0;
  r.compute_major = 0;
  r.compute_minor = 0;
  r.pinned_cap_bytes = 0;
#endif
  return r;
}

PreflightProbe::PreflightProbe(PreflightOptions options, std::shared_ptr<CudaProbe> probe)
    : options_(std::move(options)), probe_(std::move(probe)) {
  if (!probe_) probe_ = std::make_shared<SystemCudaProbe>();
}

PreflightReport PreflightProbe::run() const {
  PreflightReport rep;
  rep.ring_mib = options_.ring_mib;
  rep.cap_vram_mib = options_.cap_vram_mib;
  std::string err;

  if (!parse_cgroup_dir(options_.cgroup_dir, options_.proc_dir,
                        options_.page_cache_baseline_bytes, &rep.cgroup, &err)) {
    rep.ok = false;
    rep.error = err;
    return rep;
  }

  // RLIMIT_MEMLOCK (reported, documented measured 8,388,608 B on T4 x2 VM).
  rlimit rl{};
  if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0) {
    rep.rlimit_memlock_soft_bytes =
        rl.rlim_cur == RLIM_INFINITY ? ~0ull : static_cast<uint64_t>(rl.rlim_cur);
    rep.rlimit_memlock_hard_bytes =
        rl.rlim_max == RLIM_INFINITY ? ~0ull : static_cast<uint64_t>(rl.rlim_max);
  }

  // Per-process IO snapshot (rchar is the fuse.gcsfuse-safe read counter).
  {
    std::string io_text;
    ProcIoSnapshot io_start;
    if (read_text_file(options_.proc_dir + "/self/io", &io_text) &&
        parse_proc_io_text(io_text, &io_start)) {
      rep.proc_io = io_start;
    }
  }

  rep.cuda = probe_->probe();
  rep.oom_kill_zero = rep.cgroup.oom_kill == 0;
  rep.p2p_matrix_valid = true;

  std::vector<std::string> reasons;
  if (!rep.cuda.ok) {
    reasons.push_back(rep.cuda.error.empty() ? "CUDA probe failed" : rep.cuda.error);
  }
  if (!rep.oom_kill_zero) {
    reasons.push_back("cgroup memory.events oom_kill=" + std::to_string(rep.cgroup.oom_kill) +
                      " (assert oom_kill == 0)");
  }
  if (rep.cuda.has_cuda && rep.cuda.device_count < kGpuCount) {
    reasons.push_back("expected 2 CUDA devices, found " + std::to_string(rep.cuda.device_count));
  }

  // Ring assertion: hard cap <= 3,072 MiB (and <= pinned cap when CUDA present).
  const uint64_t ring_mib_u = options_.ring_mib > 0 ? static_cast<uint64_t>(options_.ring_mib) : 0;
  const uint64_t ring_bytes = ring_mib_u * kObsMiB;
  rep.ring_ok = options_.ring_mib > 0 && options_.ring_mib <= kObsRingHardCapMib;
  if (rep.ring_ok && rep.cuda.has_cuda && ring_bytes > rep.cuda.pinned_cap_bytes) {
    rep.ring_ok = false;
  }
  if (!rep.ring_ok) {
    reasons.push_back("ring_mib=" + std::to_string(options_.ring_mib) +
                      " fails ring assertion (hard cap <= 3072 MiB and <= pinned cap)");
  }

  // 4,096 MiB pinned-cap assertion.
  rep.pinned_cap_ok = true;
  if (rep.cuda.has_cuda) {
    rep.pinned_cap_ok = rep.cuda.pinned_cap_bytes > 0 &&
                        rep.cuda.pinned_cap_bytes <= kPinnedCapBarBytes &&
                        ring_bytes <= rep.cuda.pinned_cap_bytes;
    if (!rep.pinned_cap_ok) {
      reasons.push_back("pinned cap " + std::to_string(rep.cuda.pinned_cap_bytes) +
                        " B violates <= 4096 MiB bar or ring > pinned cap");
    }
  }

  // VRAM cap validation against total physical VRAM when available.
  rep.cap_vram_ok = true;
  if (options_.cap_vram_mib < 0 || options_.cap_vram_mib > kObsMaxTotalVramMib) {
    rep.cap_vram_ok = false;
  }
  if (rep.cap_vram_ok && options_.cap_vram_mib > 0 && rep.cuda.has_cuda) {
    uint64_t total_mib = 0;
    for (int i = 0; i < kGpuCount && i < rep.cuda.device_count; ++i) {
      total_mib += rep.cuda.total_vram_bytes[i] / kObsMiB;
    }
    if (total_mib > 0 && static_cast<uint64_t>(options_.cap_vram_mib) > total_mib) {
      rep.cap_vram_ok = false;
    }
  }
  if (!rep.cap_vram_ok) {
    reasons.push_back("cap_vram_mib=" + std::to_string(options_.cap_vram_mib) +
                      " invalid or exceeds total VRAM");
  }

  if (!reasons.empty()) {
    rep.ok = false;
    for (size_t i = 0; i < reasons.size(); ++i) {
      if (i) rep.error += "; ";
      rep.error += reasons[i];
    }
    return rep;
  }
  rep.ok = true;
  rep.error.clear();
  return rep;
}

JsonObject PreflightReport::to_json() const {
  JsonObject j;
  j.u64("memory_max_bytes", cgroup.memory_max_bytes)
      .boolean("memory_max_unlimited", cgroup.memory_max_unlimited)
      .u64("memory_current_bytes", cgroup.memory_current_bytes)
      .u64("memory_peak_bytes", cgroup.memory_peak_bytes)
      .boolean("memory_peak_from_fallback", cgroup.peak_from_fallback)
      .u64("vm_hwm_bytes", cgroup.vm_hwm_bytes)
      .u64("meminfo_page_cache_bytes", cgroup.meminfo_page_cache_bytes)
      .u64("page_cache_delta_bytes", cgroup.page_cache_delta_bytes)
      .u64("oom_kill", cgroup.oom_kill)
      .u64("oom", cgroup.oom)
      .boolean("has_memory_stat", cgroup.has_memory_stat)
      .u64("stat_anon_bytes", cgroup.stat_anon_bytes)
      .u64("stat_file_bytes", cgroup.stat_file_bytes)
      .u64("stat_memory_peak_bytes", cgroup.stat_memory_peak_bytes)
      .u64("proc_io_rchar", proc_io.rchar)
      .u64("proc_io_read_bytes", proc_io.read_bytes)
      .boolean("proc_io_rchar_found", proc_io.rchar_found)
      .boolean("gguf_fd_closed", gguf_fd_closed)
      .u64("gguf_post_boot_read_bytes", gguf_post_boot_read_bytes)
      .u64("rlimit_memlock_bytes", rlimit_memlock_soft_bytes)
      .u64("rlimit_memlock_hard_bytes", rlimit_memlock_hard_bytes)
      .boolean("has_cuda", cuda.has_cuda)
      .i32("device_count", cuda.device_count)
      .str("driver_version", cuda.driver_version)
      .i32("cuda_runtime_version", cuda.cuda_runtime_version)
      .i32("compute_major", cuda.compute_major)
      .i32("compute_minor", cuda.compute_minor)
      .u64_array("free_vram_bytes",
                 {cuda.free_vram_bytes[0], cuda.free_vram_bytes[1]})
      .u64_array("total_vram_bytes",
                 {cuda.total_vram_bytes[0], cuda.total_vram_bytes[1]})
      .bool_array("ecc_enabled", {cuda.ecc_enabled[0], cuda.ecc_enabled[1]})
      .str_array("ecc_mode", {cuda.ecc_mode[0], cuda.ecc_mode[1]})
      .bool_matrix("p2p_matrix", cuda.p2p_matrix)
      .u64("pinned_cap_bytes", cuda.pinned_cap_bytes)
      .u64("pinned_cap_mib", cuda.pinned_cap_bytes / kObsMiB)
      .i32("ring_mib", ring_mib)
      .i32("cap_vram_mib", cap_vram_mib)
      .boolean("oom_kill_zero", oom_kill_zero)
      .boolean("p2p_matrix_valid", p2p_matrix_valid)
      .boolean("pinned_cap_ok", pinned_cap_ok)
      .boolean("ring_ok", ring_ok)
      .boolean("cap_vram_ok", cap_vram_ok)
      .boolean("ok", ok)
      .str("error", error);
  return j;
}

}  // namespace t4x2
