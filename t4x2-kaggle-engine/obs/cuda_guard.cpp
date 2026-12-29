#include "cuda_guard.hpp"
#include "cli.hpp"

#include <csignal>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <unistd.h>

#ifdef T4X2_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

namespace t4x2 {

namespace {
TeardownGuard* g_active_guard = nullptr;
volatile std::sig_atomic_t g_last_signal = 0;
bool g_atexit_registered = false;

struct ErrorEntry {
  int code;
  const char* name;
  const char* string;
};

const ErrorEntry kErrors[] = {
    {1, "cudaErrorInvalidValue", "invalid argument"},
    {2, "cudaErrorMemoryAllocation", "out of memory"},
    {3, "cudaErrorInitializationError", "initialization error"},
    {4, "cudaErrorCudartUnloading", "driver shutting down"},
    {5, "cudaErrorProfilerDisabled", "profiler disabled"},
    {6, "cudaErrorProfilerNotInitialized", "profiler not initialized"},
    {7, "cudaErrorProfilerAlreadyStarted", "profiler already started"},
    {8, "cudaErrorProfilerAlreadyStopped", "profiler already stopped"},
    {9, "cudaErrorInvalidConfiguration", "invalid configuration argument"},
    {10, "cudaErrorInvalidPitchValue", "invalid pitch value"},
    {11, "cudaErrorInvalidSymbol", "invalid device symbol"},
    {12, "cudaErrorInvalidHostPointer", "invalid host pointer"},
    {13, "cudaErrorInvalidDevicePointer", "invalid device pointer"},
    {14, "cudaErrorInvalidTexture", "invalid texture"},
    {15, "cudaErrorInvalidTextureBinding", "invalid texture binding"},
    {16, "cudaErrorInvalidChannelDescriptor", "invalid channel descriptor"},
    {17, "cudaErrorInvalidMemcpyDirection", "invalid memcpy direction"},
    {18, "cudaErrorAddressOfConstant", "address of constant"},
    {19, "cudaErrorTextureFetchFailed", "texture fetch failed"},
    {20, "cudaErrorTextureNotBound", "texture not bound"},
    {21, "cudaErrorInvalidChannelFormat", "invalid channel format"},
    {22, "cudaErrorInvalidTextureFilter", "invalid texture filter"},
    {23, "cudaErrorInvalidTextureWrap", "invalid texture wrap"},
    {24, "cudaErrorInvalidSurface", "invalid surface"},
    {33, "cudaErrorInvalidResourceHandle", "invalid resource handle"},
    {34, "cudaErrorInvalidDevice", "invalid device"},
    {35, "cudaErrorInsufficientDriver", "CUDA driver version is insufficient"},
    {36, "cudaErrorInvalidSymbol", "invalid symbol"},
    {37, "cudaErrorMapBufferObjectFailed", "map buffer object failed"},
    {38, "cudaErrorUnmapBufferObjectFailed", "unmap buffer object failed"},
    {39, "cudaErrorArrayIsMapped", "array is mapped"},
    {40, "cudaErrorAlreadyMapped", "already mapped"},
    {41, "cudaErrorNoKernelImageForDevice", "no kernel image for device"},
    {42, "cudaErrorAlreadyAcquired", "already acquired"},
    {43, "cudaErrorNotMapped", "not mapped"},
    {44, "cudaErrorNotMappedAsArray", "not mapped as array"},
    {45, "cudaErrorNotMappedAsPointer", "not mapped as pointer"},
    {46, "cudaErrorECCUncorrectable", "uncorrectable ECC error"},
    {47, "cudaErrorLifetimeIsMapped", "lifetime is mapped"},
    {48, "cudaErrorHostMemoryAlreadyRegistered", "host memory already registered"},
    {49, "cudaErrorHostMemoryNotRegistered", "host memory not registered"},
    {50, "cudaErrorOperatingSystem", "operating system error"},
    {68, "cudaErrorInvalidDeviceFunction", "invalid device function"},
    {74, "cudaErrorInvalidDevice", "invalid device ordinal"},
    {98, "cudaErrorInvalidDevice", "invalid device"},
    {100, "cudaErrorNoDevice", "no CUDA-capable device is detected"},
    {101, "cudaErrorInvalidDevice", "invalid device ordinal"},
};
}  // namespace

CudaErrorInfo cuda_error_info(int code, const std::string& op, const std::string& context) {
  CudaErrorInfo info;
  info.code = code;
  info.op = op;
  info.context = context;
  if (code == 0) {
    info.name = "cudaSuccess";
    info.string = "no error";
    return info;
  }
  for (const auto& e : kErrors) {
    if (e.code == code) {
      info.name = e.name;
      info.string = e.string;
      return info;
    }
  }
#ifdef T4X2_ENABLE_CUDA
  const char* n = cudaGetErrorName(static_cast<cudaError_t>(code));
  const char* s = cudaGetErrorString(static_cast<cudaError_t>(code));
  info.name = (n && n[0]) ? n : "cudaErrorUnknown";
  info.string = (s && s[0]) ? s : ("unknown CUDA error " + std::to_string(code));
#else
  info.name = "cudaErrorUnknown";
  info.string = "unknown CUDA error " + std::to_string(code);
#endif
  return info;
}

bool t4x2_cuda_check_and_log(int code, const std::string& op, const std::string& context,
                             TelemetryLogger* logger) {
  if (code == 0) return true;
  CudaErrorInfo info = cuda_error_info(code, op, context);
  if (logger) {
    JsonObject j;
    j.i32("code", info.code)
        .str("name", info.name)
        .str("string", info.string)
        .str("op", info.op)
        .str("context", info.context)
        .str("kind", "cuda_check");
    logger->log_error(j);
  }
  return false;
}

GpuMemorySnapshot SystemTeardownMemorySource::query() {
  GpuMemorySnapshot snap;
#ifdef T4X2_ENABLE_CUDA
  int count = 0;
  cudaError_t e = cudaGetDeviceCount(&count);
  if (e != cudaSuccess) {
    snap.ok = false;
    snap.error = std::string("cudaGetDeviceCount: ") + cudaGetErrorString(e);
    return snap;
  }
  int n = count < 2 ? count : 2;
  for (int i = 0; i < n; ++i) {
    if (cudaSetDevice(i) != cudaSuccess) {
      snap.ok = false;
      snap.error = "cudaSetDevice failed during teardown query";
      return snap;
    }
    size_t free_b = 0, total_b = 0;
    e = cudaMemGetInfo(&free_b, &total_b);
    if (e != cudaSuccess) {
      snap.ok = false;
      snap.error = std::string("cudaMemGetInfo: ") + cudaGetErrorString(e);
      return snap;
    }
    snap.free_bytes[i] = static_cast<uint64_t>(free_b);
    snap.total_bytes[i] = static_cast<uint64_t>(total_b);
    snap.used_bytes[i] = static_cast<uint64_t>(total_b) - static_cast<uint64_t>(free_b);
  }
#else
  // CPU-only build: no GPU allocations can leak.
  snap.ok = true;
  snap.used_bytes[0] = snap.used_bytes[1] = 0;
  snap.free_bytes[0] = snap.free_bytes[1] = 0;
  snap.total_bytes[0] = snap.total_bytes[1] = 0;
#endif
  // Best-effort cgroup oom_kill probe.
  std::ifstream ev("/sys/fs/cgroup/memory.events");
  std::string key;
  uint64_t val = 0;
  while (ev >> key >> val) {
    if (key == "oom_kill") snap.oom_kill = val;
  }
  snap.engine_pids = 0;
  return snap;
}

TeardownGuard::TeardownGuard(TelemetryLogger* logger, std::unique_ptr<TeardownMemorySource> source)
    : logger_(logger), source_(std::move(source)) {
  if (!source_) source_ = std::make_unique<SystemTeardownMemorySource>();
}

TeardownGuard::~TeardownGuard() {
  if (!done_) teardown("destructor");
  if (g_active_guard == this) g_active_guard = nullptr;
}

void TeardownGuard::register_cleanup(std::function<void()> fn, const std::string& name) {
  cleanups_.emplace_back(name, std::move(fn));
}

void TeardownGuard::set_process_handlers(bool install_atexit) {
  g_active_guard = this;
  struct sigaction sa {};
  sa.sa_handler = &TeardownGuard::signal_handler;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = 0;
  sigaction(SIGINT, &sa, nullptr);
  sigaction(SIGTERM, &sa, nullptr);
  if (install_atexit && !g_atexit_registered) {
    std::atexit(&TeardownGuard::atexit_handler);
    g_atexit_registered = true;
  }
}

void TeardownGuard::signal_handler(int sig) {
  g_last_signal = sig;
  if (g_active_guard) {
    std::string reason = "signal:";
    reason += (sig == SIGINT) ? "SIGINT" : (sig == SIGTERM ? "SIGTERM" : "OTHER");
    g_active_guard->teardown(reason);
  }
  _exit(128 + sig);
}

void TeardownGuard::atexit_handler() {
  if (g_active_guard && !g_active_guard->done_) {
    g_active_guard->teardown("atexit");
  }
}

int TeardownGuard::last_signal() { return static_cast<int>(g_last_signal); }

TeardownResult TeardownGuard::teardown(const std::string& reason) {
  if (done_) return result_;
  done_ = true;

  TeardownResult res;
  // Destroy graphs/caches and sync before querying memory.
  for (auto& entry : cleanups_) {
    try {
      if (entry.second) entry.second();
      res.actions.push_back(entry.first);
    } catch (...) {
      res.actions.push_back(entry.first + ":exception");
    }
  }

  GpuMemorySnapshot snap;
  if (source_) {
    snap = source_->query();
    ++query_count_;
  } else {
    snap.ok = false;
    snap.error = "no teardown memory source";
  }
  res.actions.push_back("query_memory");

  if (!snap.ok) {
    res.ok = false;
    res.error = snap.error.empty() ? "teardown memory query failed" : snap.error;
    res.oom_kill = snap.oom_kill;
    res.oom_kill_zero = snap.oom_kill == 0;
    res.engine_pids = snap.engine_pids;
    res.engine_pids_zero = snap.engine_pids == 0;
    res.within_hard_bar = false;
    res.at_target = false;
    for (int g = 0; g < 2; ++g) {
      res.leaked_mib[g] = (snap.used_bytes[g] + kObsMiB - 1) / kObsMiB;
    }
  } else {
    res.oom_kill = snap.oom_kill;
    res.oom_kill_zero = snap.oom_kill == 0;
    res.engine_pids = snap.engine_pids;
    res.engine_pids_zero = snap.engine_pids == 0;
    res.within_hard_bar = true;
    res.at_target = true;
    for (int g = 0; g < 2; ++g) {
      res.leaked_mib[g] = (snap.used_bytes[g] + kObsMiB - 1) / kObsMiB;
      if (snap.used_bytes[g] > kTeardownHardBarBytes) res.within_hard_bar = false;
      if (snap.used_bytes[g] != 0) res.at_target = false;
    }
    std::string err;
    if (!res.within_hard_bar) {
      err += "teardown VRAM exceeds 256 MiB/GPU hard bar (0/0 MiB target): leaked_mib=[" +
             std::to_string(res.leaked_mib[0]) + "," + std::to_string(res.leaked_mib[1]) + "]";
    }
    if (!res.oom_kill_zero) {
      if (!err.empty()) err += "; ";
      err += "cgroup oom_kill=" + std::to_string(res.oom_kill) + " (assert oom_kill == 0)";
    }
    if (!res.engine_pids_zero) {
      if (!err.empty()) err += "; ";
      err += "lingering engine PIDs=" + std::to_string(res.engine_pids) + " (expected 0)";
    }
    res.ok = res.within_hard_bar && res.oom_kill_zero && res.engine_pids_zero;
    if (!res.ok) {
      res.error = err;
    } else {
      res.error.clear();
    }
  }

  result_ = res;

  if (logger_) {
    JsonObject j;
    j.str("kind", "teardown")
        .str("op", "teardown")
        .str("context", reason)
        .str("reason", reason)
        .i32("code", res.ok ? 0 : 1)
        .str("name", res.ok ? "cudaSuccess" : "teardown_failed")
        .str("string", res.ok ? "clean teardown" : res.error)
        .boolean("ok", res.ok)
        .boolean("within_hard_bar", res.within_hard_bar)
        .boolean("at_target", res.at_target)
        .boolean("oom_kill_zero", res.oom_kill_zero)
        .boolean("engine_pids_zero", res.engine_pids_zero)
        .i32("engine_pids", res.engine_pids)
        .u64("oom_kill", res.oom_kill)
        .u64_array("leaked_mib", {res.leaked_mib[0], res.leaked_mib[1]})
        .u64("hard_bar_mib", kTeardownHardBarMib)
        .str_array("actions", res.actions)
        .str("error", res.error);
    logger_->log_error(j);
  }
  return res;
}

}  // namespace t4x2
