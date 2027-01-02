#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace t4x2 {

constexpr int kObsRingHardCapMib = 3072;
constexpr int kObsRingDefaultMib = 1280;
constexpr int kObsRingRecommendedMinMib = 1024;
constexpr int kObsRingRecommendedMaxMib = 1536;
constexpr int kObsMaxTotalVramMib = 30720;  // 2 x 15,360 MiB T4
constexpr int kObsCtxSizeDefault = 4096;
constexpr int kObsCtxSizeMin = 512;
constexpr uint64_t kObsMiB = 1024ull * 1024ull;

struct ObsConfig {
  std::string obs_dir;
  std::string obs_jsonl;
  std::string dump_layer;
  std::string profile = "off";  // off | step | full
  std::string model;
  int cap_vram_mib = 0;  // 0 = unset, otherwise 1..30720
  int t4x2_tp_cache = 1;  // 1 = v1 TP=2 cache (-sm tensor), 0 = clean v0 -sm layer rollback
  int ring_mib = kObsRingDefaultMib;
  int ctx_size = kObsCtxSizeDefault;  // >= 512 (default 4096)
  std::string p2p_mode = "auto";  // auto | on | off
  std::string parity_oracle;
  bool plan_only = false;
  std::string exec_backend;
  std::string model_path;
  std::string oracle_dir;
  bool verify_sha256 = false;
  std::vector<std::string> backend_args;
};

enum class CliStatus { Ok, Help, Error };

struct CliResult {
  CliStatus status = CliStatus::Error;
  ObsConfig cfg;
  std::string error;
  std::string usage;
};

// Canonical unified CLI/env parser. Env entries are KEY=VALUE style pairs;
// only T4X2_* variables are inspected and unknown T4X2_* variables fail loud.
CliResult cli_parse_args(const std::vector<std::string>& args,
                         const std::vector<std::pair<std::string, std::string>>& env);

// Process-real argc/argv/environ variant.
CliResult cli_parse(int argc, const char* const* argv);
CliResult cli_parse(int argc, const char* const* argv, char* const* envp);

const std::string& cli_usage();

}  // namespace t4x2
