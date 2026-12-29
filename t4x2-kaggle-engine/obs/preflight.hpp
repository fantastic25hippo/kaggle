#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "telemetry.hpp"

namespace t4x2 {

constexpr int kGpuCount = 2;
constexpr uint64_t kPinnedCapBarBytes = 4096ull * 1024ull * 1024ull;

struct CgroupInfo {
  bool has_memory_max = false;
  bool memory_max_unlimited = false;
  uint64_t memory_max_bytes = 0;
  bool has_memory_current = false;
  uint64_t memory_current_bytes = 0;
  bool has_memory_peak = false;
  uint64_t memory_peak_bytes = 0;
  bool peak_from_fallback = false;
  uint64_t vm_hwm_bytes = 0;
  uint64_t meminfo_page_cache_bytes = 0;
  uint64_t page_cache_baseline_bytes = 0;
  uint64_t page_cache_delta_bytes = 0;
  bool events_found = false;
  uint64_t oom_kill = 0;
  uint64_t oom = 0;
};

struct CudaProbeResult {
  bool ok = true;
  std::string error;
  bool has_cuda = false;
  int device_count = 0;
  std::string driver_version;
  int cuda_runtime_version = 0;
  int compute_major = 0;
  int compute_minor = 0;
  uint64_t free_vram_bytes[kGpuCount] = {0, 0};
  uint64_t total_vram_bytes[kGpuCount] = {0, 0};
  bool ecc_enabled[kGpuCount] = {false, false};
  std::string ecc_mode[kGpuCount];
  bool p2p_matrix[kGpuCount][kGpuCount] = {{false, false}, {false, false}};
  uint64_t pinned_cap_bytes = 0;
};

// Mockable CUDA probe interface. CPU-only builds (#ifndef T4X2_ENABLE_CUDA)
// use SystemCudaProbe's deterministic no-GPU result; tests inject mocks.
class CudaProbe {
 public:
  virtual ~CudaProbe() = default;
  virtual CudaProbeResult probe() const = 0;
};

class SystemCudaProbe : public CudaProbe {
 public:
  CudaProbeResult probe() const override;
};

struct PreflightOptions {
  std::string cgroup_dir = "/sys/fs/cgroup";
  std::string proc_dir = "/proc";
  uint64_t page_cache_baseline_bytes = 0;
  int ring_mib = 1280;
  int cap_vram_mib = 0;
};

struct PreflightReport {
  CgroupInfo cgroup;
  uint64_t rlimit_memlock_soft_bytes = 0;
  uint64_t rlimit_memlock_hard_bytes = 0;
  CudaProbeResult cuda;
  int ring_mib = 0;
  int cap_vram_mib = 0;
  bool oom_kill_zero = false;
  bool p2p_matrix_valid = true;
  bool pinned_cap_ok = true;
  bool ring_ok = true;
  bool cap_vram_ok = true;
  bool ok = false;
  std::string error;

  JsonObject to_json() const;
};

class PreflightProbe {
 public:
  PreflightProbe(PreflightOptions options, std::shared_ptr<CudaProbe> probe);

  PreflightReport run() const;

  static bool parse_cgroup_dir(const std::string& cgroup_dir, const std::string& proc_dir,
                               uint64_t page_cache_baseline_bytes, CgroupInfo* out,
                               std::string* err);

 private:
  PreflightOptions options_;
  std::shared_ptr<CudaProbe> probe_;
};

}  // namespace t4x2
