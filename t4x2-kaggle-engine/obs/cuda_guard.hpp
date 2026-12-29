#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "telemetry.hpp"

namespace t4x2 {

constexpr uint64_t kTeardownHardBarMib = 256;
constexpr uint64_t kTeardownHardBarBytes = kTeardownHardBarMib * 1024ull * 1024ull;
constexpr int kTeardownTargetMib = 0;

struct CudaErrorInfo {
  int code = 0;
  std::string name;
  std::string string;
  std::string op;
  std::string context;
  bool ok() const { return code == 0; }
};

CudaErrorInfo cuda_error_info(int code, const std::string& op = std::string(),
                              const std::string& context = std::string());

// On non-zero code: emits a structured JSONL `error` record with
// code/name/string/op/context and returns false. Code 0 is silent success.
bool t4x2_cuda_check_and_log(int code, const std::string& op, const std::string& context,
                             TelemetryLogger* logger);

// CUDA_CHECK forensics macro: evaluates expr, logs on failure, returns false
// from the enclosing bool-returning function.
#define CUDA_CHECK(logger, expr, op, context)                                      \
  do {                                                                             \
    int _t4x2_cuda_rc = static_cast<int>(expr);                                    \
    if (!t4x2::t4x2_cuda_check_and_log(_t4x2_cuda_rc, (op), (context), (logger))) \
      return false;                                                                \
  } while (0)

#define CUDA_CHECK_VOID(logger, expr, op, context)                                 \
  do {                                                                             \
    int _t4x2_cuda_rc = static_cast<int>(expr);                                    \
    if (!t4x2::t4x2_cuda_check_and_log(_t4x2_cuda_rc, (op), (context), (logger))) \
      return;                                                                      \
  } while (0)

#define T4X2_CUDA_CHECK CUDA_CHECK

struct GpuMemorySnapshot {
  bool ok = true;
  std::string error;
  uint64_t used_bytes[2] = {0, 0};
  uint64_t free_bytes[2] = {0, 0};
  uint64_t total_bytes[2] = {0, 0};
  uint64_t oom_kill = 0;
  int engine_pids = 0;
};

// Mockable post-teardown memory query interface.
class TeardownMemorySource {
 public:
  virtual ~TeardownMemorySource() = default;
  virtual GpuMemorySnapshot query() = 0;
};

class SystemTeardownMemorySource : public TeardownMemorySource {
 public:
  GpuMemorySnapshot query() override;
};

struct TeardownResult {
  bool ok = false;
  bool within_hard_bar = false;
  bool at_target = false;
  bool oom_kill_zero = false;
  bool engine_pids_zero = false;
  uint64_t leaked_mib[2] = {0, 0};
  uint64_t oom_kill = 0;
  int engine_pids = 0;
  std::vector<std::string> actions;
  std::string error;
};

// Single teardown gate: destroy graphs/caches, sync, query VRAM, enforce
// <=256 MiB/GPU hard bar (0/0 MiB target), oom_kill==0 and zero PIDs.
// Handles SIGINT/SIGTERM and atexit with clean JSONL emission.
class TeardownGuard {
 public:
  TeardownGuard(TelemetryLogger* logger, std::unique_ptr<TeardownMemorySource> source);
  ~TeardownGuard();

  TeardownGuard(const TeardownGuard&) = delete;
  TeardownGuard& operator=(const TeardownGuard&) = delete;

  void register_cleanup(std::function<void()> fn, const std::string& name = "cleanup");
  void set_process_handlers(bool install_atexit = true);
  TeardownResult teardown(const std::string& reason);
  bool teardown_done() const { return done_; }
  const TeardownResult& last_result() const { return result_; }
  uint64_t query_count() const { return query_count_; }

  static int last_signal();

 private:
  static void signal_handler(int sig);
  static void atexit_handler();

  TelemetryLogger* logger_ = nullptr;
  std::unique_ptr<TeardownMemorySource> source_;
  std::vector<std::pair<std::string, std::function<void()>>> cleanups_;
  bool done_ = false;
  uint64_t query_count_ = 0;
  TeardownResult result_;
};

}  // namespace t4x2
