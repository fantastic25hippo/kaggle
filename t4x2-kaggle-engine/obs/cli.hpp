#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace t4x2 {

constexpr int kRingHardCapMib = 3072;
constexpr int kRingDefaultMib = 1280;
constexpr int kRingRecommendedMinMib = 1024;
constexpr int kRingRecommendedMaxMib = 1536;
constexpr int kMaxTotalVramMib = 30720;  // 2 x 15,360 MiB T4
constexpr uint64_t kMiB = 1024ull * 1024ull;

struct ObsConfig {
  std::string obs_dir;
  std::string obs_jsonl;
  std::string dump_layer;
  std::string profile = "off";  // off | step | full
  std::string model;
  int cap_vram_mib = 0;  // 0 = unset, otherwise 1..30720
  int ring_mib = kRingDefaultMib;
  std::string p2p_mode = "auto";  // auto | on | off
  std::string parity_oracle;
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
