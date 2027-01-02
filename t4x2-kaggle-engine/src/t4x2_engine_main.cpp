// t4x2-engine: integrated Pillar 0 obs + runtime capacity planner + model registry CLI.
// Supports --plan-only (boot + memory_plan JSONL, integrity/spill assertions, launch
// argument recommendation) and --exec-backend (spawn patched t4x2-llama-server and
// capture T4X2_OBS_MOE telemetry with TeardownGuard on exit/SIGTERM/SIGINT).
#include "cli.hpp"
#include "preflight.hpp"
#include "telemetry.hpp"
#include "waterfall.hpp"
#include "cuda_guard.hpp"

#include "capacity_planner.hpp"
#include "transport.hpp"
#include "registry.hpp"
#include "arch_descriptor.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef T4X2_SOURCE_DIR
#define T4X2_SOURCE_DIR "."
#endif

namespace obs = t4x2;
using namespace t4x2;

namespace {

constexpr double kH2dBandwidthBytesPerSec = 12.34e9; // shared half-duplex PHB model

// SHA-256 via external `sha256sum` (fork/execvp over pipe, no shell, no
// OpenSSL dev headers). Works identically on the local host and Kaggle VM.
bool sha256_of_file(const std::string& path, std::string* out_hex, std::string* err) {
  int pipefd[2];
  if (::pipe(pipefd) != 0) {
    if (err) *err = std::string("pipe failed: ") + std::strerror(errno);
    return false;
  }
  pid_t pid = ::fork();
  if (pid < 0) {
    ::close(pipefd[0]);
    ::close(pipefd[1]);
    if (err) *err = std::string("fork failed: ") + std::strerror(errno);
    return false;
  }
  if (pid == 0) {
    ::close(pipefd[0]);
    ::dup2(pipefd[1], STDOUT_FILENO);
    ::close(pipefd[1]);
    char* argv[] = {const_cast<char*>("sha256sum"), const_cast<char*>("--"),
                    const_cast<char*>(path.c_str()), nullptr};
    ::execvp("sha256sum", argv);
    ::_exit(127);
  }
  ::close(pipefd[1]);
  std::string output;
  char buf[4096];
  for (;;) {
    ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
    if (n < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (n == 0) break;
    output.append(buf, static_cast<size_t>(n));
  }
  ::close(pipefd[0]);
  int status = 0;
  pid_t wr = 0;
  do { wr = ::waitpid(pid, &status, 0); } while (wr < 0 && errno == EINTR);
  if (wr < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    if (err) *err = "sha256sum failed for: " + path;
    return false;
  }
  // Output is "<64-hex>  <path>"; take the first whitespace-delimited token.
  size_t sp = output.find_first_of(" \t\r\n");
  std::string hex = output.substr(0, sp);
  bool valid = hex.size() == 64;
  for (char c : hex) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) valid = false;
  }
  if (!valid) {
    if (err) *err = "sha256sum returned malformed digest for: " + path;
    return false;
  }
  for (char& c : hex) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  *out_hex = hex;
  return true;
}

std::string lower_copy(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

bool contains_ci(const std::string& hay, const std::string& needle) {
  if (needle.empty()) return true;
  return lower_copy(hay).find(lower_copy(needle)) != std::string::npos;
}

std::string read_all(const std::string& path, bool* ok = nullptr) {
  std::ifstream f(path, std::ios::binary);
  if (!f.is_open()) { if (ok) *ok = false; return ""; }
  std::ostringstream ss; ss << f.rdbuf();
  if (ok) *ok = true;
  return ss.str();
}

struct OracleInfo {
  std::string path;
  std::string model;
  std::string model_filename;
  std::string model_sha256;
  std::string architecture;
  std::string gguf_magic = "GGUF";
  uint64_t model_size_bytes = 0;
  bool parsed = false;
};

bool parse_oracle_file(const std::string& path, OracleInfo* out, std::string* err) {
  bool ok = false;
  std::string text = read_all(path, &ok);
  if (!ok) { if (err) *err = "cannot read oracle file: " + path; return false; }
  JsonValue root;
  std::string jerr;
  if (!parse_json(text, &root, &jerr)) {
    if (err) *err = "oracle JSON parse failed (" + jerr + "): " + path;
    return false;
  }
  OracleInfo o;
  o.path = path;
  if (!root.get_string("architecture", &o.architecture) || o.architecture.empty()) {
    if (err) *err = "oracle missing architecture: " + path;
    return false;
  }
  root.get_string("model", &o.model);
  root.get_string("model_filename", &o.model_filename);
  root.get_string("model_sha256", &o.model_sha256);
  std::string magic;
  if (root.get_string("gguf_magic", &magic) && !magic.empty()) o.gguf_magic = magic;
  double sz = 0.0;
  if (!root.get_double("model_size_bytes", &sz) || sz <= 0.0) {
    if (err) *err = "oracle missing model_size_bytes: " + path;
    return false;
  }
  o.model_size_bytes = static_cast<uint64_t>(sz);
  o.parsed = true;
  *out = o;
  return true;
}

std::string filename_stem(const std::string& path) {
  return std::filesystem::path(path).stem().string();
}

bool oracle_matches(const OracleInfo& o, const std::string& query) {
  if (query.empty()) return false;
  const std::string q = lower_copy(query);
  const std::string qstem = lower_copy(filename_stem(query));
  auto eq = [&](const std::string& s) { return lower_copy(s) == q; };
  if (eq(o.architecture) || eq(o.model) || eq(o.model_filename) || eq(filename_stem(o.model_filename)) ||
      eq(filename_stem(o.path))) return true;
  if (contains_ci(o.architecture, q) || contains_ci(o.model, q) || contains_ci(o.model_filename, q) ||
      contains_ci(filename_stem(o.path), qstem) || contains_ci(o.model_filename, qstem)) return true;
  return false;
}

bool load_oracle(const ObsConfig& cfg, OracleInfo* out, std::string* err) {
  if (!cfg.parity_oracle.empty()) {
    return parse_oracle_file(cfg.parity_oracle, out, err);
  }
  std::vector<std::string> dirs;
  if (!cfg.oracle_dir.empty()) dirs.push_back(cfg.oracle_dir);
  dirs.push_back(std::string(T4X2_SOURCE_DIR) + "/oracles");
  dirs.push_back("t4x2-kaggle-engine/oracles");
  dirs.push_back("oracles");
  dirs.push_back("../oracles");
  std::vector<OracleInfo> all;
  for (const auto& d : dirs) {
    std::error_code ec;
    if (!std::filesystem::is_directory(d, ec)) continue;
    for (const auto& entry : std::filesystem::directory_iterator(d, ec)) {
      if (ec) break;
      if (entry.path().extension() != ".json") continue;
      OracleInfo o;
      std::string e2;
      if (parse_oracle_file(entry.path().string(), &o, &e2)) all.push_back(o);
    }
    if (!all.empty()) break;
  }
  if (all.empty()) {
    if (err) *err = "no oracle summaries found (set --oracle-dir or --parity-oracle)";
    return false;
  }
  if (cfg.model.empty()) {
    if (err) *err = "--model is required to select a model oracle";
    return false;
  }
  for (const auto& o : all) {
    if (oracle_matches(o, cfg.model)) { *out = o; return true; }
  }
  // Also allow matching by model path filename.
  if (!cfg.model_path.empty()) {
    for (const auto& o : all) {
      if (oracle_matches(o, std::filesystem::path(cfg.model_path).filename().string())) {
        *out = o; return true;
      }
    }
  }
  if (err) *err = "no oracle matches --model '" + cfg.model + "'";
  return false;
}

struct ModelIntegrity {
  bool checked = false;
  bool ok = true;
  bool size_ok = false;
  bool magic_ok = false;
  bool sha256_checked = false;
  bool sha256_ok = false;
  bool sha256_skipped = true;
  uint64_t expected_size = 0;
  uint64_t actual_size = 0;
  std::string path;
  std::string expected_magic = "GGUF";
  std::string actual_magic;
  std::string expected_sha256;
  std::string actual_sha256;
  std::string error;
};

ModelIntegrity verify_model_integrity(const ObsConfig& cfg, const OracleInfo& oracle) {
  ModelIntegrity mi;
  mi.expected_size = oracle.model_size_bytes;
  mi.expected_magic = oracle.gguf_magic;
  mi.expected_sha256 = oracle.model_sha256;
  mi.path = cfg.model_path;
  if (mi.path.empty()) {
    mi.checked = false;
    // Fail closed: an empty model path must never silently pass when the
    // caller asked for SHA-256 verification or will exec a backend on it.
    if (cfg.verify_sha256 || !cfg.exec_backend.empty()) {
      mi.ok = false;
      mi.error = "empty model_path but verify_sha256/exec_backend requires a model file";
      return mi;
    }
    mi.ok = true;
    return mi;
  }
  mi.checked = true;
  struct stat st {};
  if (::stat(mi.path.c_str(), &st) != 0) {
    mi.ok = false;
    mi.error = "cannot stat model file: " + mi.path;
    return mi;
  }
  mi.actual_size = static_cast<uint64_t>(st.st_size);
  mi.size_ok = mi.actual_size == mi.expected_size;
  {
    std::ifstream f(mi.path, std::ios::binary);
    char magic[4] = {0, 0, 0, 0};
    if (f.is_open()) f.read(magic, 4);
    mi.actual_magic.assign(magic, 4);
    mi.magic_ok = mi.actual_magic == mi.expected_magic;
  }
  if (!mi.size_ok || !mi.magic_ok) {
    mi.ok = false;
    std::ostringstream ss;
    if (!mi.size_ok) ss << "size mismatch expected " << mi.expected_size << " actual " << mi.actual_size;
    if (!mi.magic_ok) { if (ss.tellp() > 0) ss << "; "; ss << "magic mismatch expected '" << mi.expected_magic << "' actual '" << mi.actual_magic << "'"; }
    mi.error = ss.str();
    return mi;
  }
  if (cfg.verify_sha256) {
    mi.sha256_checked = true;
    mi.sha256_skipped = false;
    if (mi.expected_sha256.empty()) {
      mi.ok = false;
      mi.sha256_ok = false;
      mi.error = "oracle has no model_sha256 to verify";
      return mi;
    }
    std::string sha_err;
    if (!sha256_of_file(mi.path, &mi.actual_sha256, &sha_err)) {
      mi.ok = false;
      mi.sha256_ok = false;
      mi.error = sha_err;
      return mi;
    }
    mi.sha256_ok = mi.actual_sha256 == mi.expected_sha256;
    if (!mi.sha256_ok) {
      mi.ok = false;
      mi.error = "sha256 mismatch expected " + mi.expected_sha256 + " actual " + mi.actual_sha256;
    }
  } else {
    mi.sha256_skipped = true;
  }
  return mi;
}

JsonObject integrity_json(const ModelIntegrity& mi) {
  JsonObject j;
  j.boolean("checked", mi.checked)
      .boolean("ok", mi.ok)
      .boolean("size_ok", mi.size_ok)
      .boolean("magic_ok", mi.magic_ok)
      .boolean("sha256_checked", mi.sha256_checked)
      .boolean("sha256_ok", mi.sha256_ok)
      .boolean("sha256_skipped", mi.sha256_skipped)
      .u64("expected_size", mi.expected_size)
      .u64("actual_size", mi.actual_size)
      .str("path", mi.path)
      .str("expected_magic", mi.expected_magic)
      .str("actual_magic", mi.actual_magic)
      .str("expected_sha256", mi.expected_sha256)
      .str("actual_sha256", mi.actual_sha256)
      .str("error", mi.error);
  return j;
}

int log_engine_error(TelemetryLogger* logger, const std::string& op, const std::string& context,
                     const std::string& msg) {
  std::fprintf(stderr, "t4x2-engine: %s: %s\n", op.c_str(), msg.c_str());
  if (logger) {
    JsonObject j;
    j.i32("code", 1).str("name", "engine_error").str("string", msg)
        .str("op", op).str("context", context).str("kind", "engine_error");
    logger->log_error(j);
  }
  return 1;
}

struct EnginePlan {
  PreflightReport preflight;
  OracleInfo oracle;
  ModelIntegrity integrity;
  const ArchDescriptor* desc = nullptr;
  CellPlan cell;
  TransportPlan transport_tg;
  TransportPlan transport_pp;
  bool effective_p2p = false;
  bool has_spill = false;
  int ctx_size = kObsCtxSizeDefault;
  int t4x2_tp_cache = 1;
  int64_t vram_guard_mib = 0;
  std::string split_mode;
  int64_t moe_cache_mib = 0;
  int64_t pin_cap_mib = 0;
  std::vector<std::string> launch_args;
  std::vector<std::pair<std::string, std::string>> env_vars;
  std::string launch_command;
};

std::string join_args(const std::vector<std::string>& args) {
  std::string out;
  for (size_t i = 0; i < args.size(); ++i) {
    if (i) out.push_back(' ');
    const std::string& a = args[i];
    bool safe = !a.empty();
    for (char c : a) {
      if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-' || c == '.' || c == '/' || c == ':' || c == ',')) {
        safe = false;
        break;
      }
    }
    if (safe) out += a;
    else out += "'" + a + "'";
  }
  return out;
}

int prepare_plan(const ObsConfig& cfg, TelemetryLogger* logger, EnginePlan* ep) {
  PreflightOptions po;
  po.ring_mib = cfg.ring_mib;
  po.cap_vram_mib = cfg.cap_vram_mib;
  PreflightProbe probe(po, std::make_shared<SystemCudaProbe>());
  ep->preflight = probe.run();
  if (logger) logger->log_boot(ep->preflight.to_json());
  if (!ep->preflight.ok) {
    return log_engine_error(logger, "preflight", "boot", ep->preflight.error);
  }

  std::string err;
  if (!load_oracle(cfg, &ep->oracle, &err)) {
    return log_engine_error(logger, "oracle_load", cfg.parity_oracle.empty() ? cfg.oracle_dir : cfg.parity_oracle, err);
  }
  ep->integrity = verify_model_integrity(cfg, ep->oracle);
  if (!ep->integrity.ok) {
    return log_engine_error(logger, "model_integrity", ep->integrity.path, ep->integrity.error);
  }

  ep->desc = find_descriptor(ep->oracle.architecture);
  if (!ep->desc) {
    return log_engine_error(logger, "model_descriptor", ep->oracle.architecture,
                            "no model plugin registered for architecture '" + ep->oracle.architecture + "'");
  }

  CapacityConfig ccfg;
  ccfg.cap_vram_mib = cfg.cap_vram_mib;
  ccfg.ring_mib = cfg.ring_mib;
  try {
    ep->cell = CapacityPlanner::plan(*ep->desc, ccfg);
    CapacityPlanner::validate_spill_set(*ep->desc, ep->cell);
    for (const auto& name : ep->cell.cold_pool_tensors) {
      bool found = false;
      for (const auto& t : ep->desc->tensors) {
        if (t.name == name) {
          found = true;
          if (!(t.routed_expert && t.residency == ResidencyClass::ColdExpertStreamable && t.spillable)) {
            return log_engine_error(logger, "spill_set_assert", name,
                                    "cold_pool subset routed_experts ONLY violated by " + name);
          }
          break;
        }
      }
      if (!found) {
        return log_engine_error(logger, "spill_set_assert", name,
                                "cold_pool tensor not present in descriptor: " + name);
      }
    }
  } catch (const std::exception& e) {
    return log_engine_error(logger, "capacity_plan", ep->desc->arch, e.what());
  }

  if (cfg.ctx_size < kObsCtxSizeMin) {
    return log_engine_error(logger, "ctx_size_budget", ep->desc->arch,
                            "requested --ctx-size " + std::to_string(cfg.ctx_size) +
                            " is below minimum " + std::to_string(kObsCtxSizeMin));
  }
  if (ep->desc->state.n_kv_bytes_per_token > 0) {
    const double kv_copies = ep->desc->tp_ep.mirror_dsa_mqa_kv_indexer ? 2.0 : 1.0;
    const double kv_gib = (static_cast<double>(cfg.ctx_size) *
                           static_cast<double>(ep->desc->state.n_kv_bytes_per_token) *
                           kv_copies) /
                          (1024.0 * 1024.0 * 1024.0);
    const double guard_total_gib = (static_cast<double>(ep->cell.guard_mib_per_gpu) * 2.0) / 1024.0;
    const double available_kv_gib = std::min(ep->desc->memory.runtime_fixed_gib,
                                             std::max(0.0, guard_total_gib - ep->cell.trunk_vram_gib));
    if (kv_gib > available_kv_gib) {
      std::ostringstream ss;
      ss << std::fixed << std::setprecision(3)
         << "requested --ctx-size " << cfg.ctx_size << " requires " << kv_gib
         << " GiB KV cache, exceeding cell KV budget " << available_kv_gib
         << " GiB (runtime_fixed_gib=" << ep->desc->memory.runtime_fixed_gib
         << ", guard_total_gib=" << guard_total_gib << ")";
      return log_engine_error(logger, "ctx_size_budget", ep->desc->arch, ss.str());
    }
  }
  ep->ctx_size = cfg.ctx_size;

  if (cfg.p2p_mode == "on") {
    ep->effective_p2p = true;
  } else if (cfg.p2p_mode == "off") {
    ep->effective_p2p = false;
  } else {
    ep->effective_p2p = ep->preflight.cuda.has_cuda && ep->preflight.cuda.device_count >= 2 &&
                        ep->preflight.cuda.p2p_matrix[0][1] && ep->preflight.cuda.p2p_matrix[1][0];
  }
  BootProbeCaps caps;
  caps.p2p_matrix = ep->effective_p2p;
  caps.gpu_count = ep->preflight.cuda.has_cuda ? ep->preflight.cuda.device_count : 2;
  caps.allreduce_per_block = ep->desc->tp_ep.allreduce_per_block;
  caps.gdp_allreduce_per_block = ep->desc->tp_ep.gdp_allreduce_per_block;
  caps.sm75_only = !ep->preflight.cuda.has_cuda ||
                   (ep->preflight.cuda.compute_major == 7 && ep->preflight.cuda.compute_minor == 5);
  try {
    ep->transport_tg = TransportSelector::select(caps, false);
    ep->transport_pp = TransportSelector::select(caps, true);
  } catch (const std::exception& e) {
    return log_engine_error(logger, "transport_select", ep->desc->arch, e.what());
  }

  ep->has_spill = ep->cell.spilled_routed_gib > 1e-9;
  const double vram_headroom_mib = static_cast<double>(ep->cell.guard_mib_per_gpu) -
                                   ep->cell.budget_vram_mib_per_gpu;
  ep->moe_cache_mib = std::max<int64_t>(1, static_cast<int64_t>(std::llround(ep->cell.hot_routed_gib * 1024.0)));
  if (vram_headroom_mib < 512.0) {
    // Keep a small per-GPU-plus-ubatch safety margin when the planner is at the guard.
    ep->moe_cache_mib = std::max<int64_t>(0, ep->moe_cache_mib - 512);
  }
  const std::string model_ref = cfg.model_path.empty() ? ep->oracle.model_filename : cfg.model_path;
  // Proven sm_75 runtime flags common to both regimes. -lv 4 maps GGML_LOG_LEVEL_INFO
  // so llama_moe_cache T4X2_OBS_MOE lines are emitted (fork default is 3).
  const std::vector<std::string> sm75_flags = {"-c", std::to_string(ep->ctx_size),
                                               "-t", "4", "-fa", "on", "-ctk", "f16", "-ctv", "f16",
                                               "-ub", "1024", "-b", "2048", "-lv", "4"};
  ep->t4x2_tp_cache = cfg.t4x2_tp_cache;
  ep->vram_guard_mib = ep->cell.guard_mib_per_gpu;
  if (cfg.t4x2_tp_cache == 1) {
    // v1 TP=2 cache: tensor split in BOTH p2p regimes (Regime C uses SHM NCCL
    // all-reduce; never fall back to layer split here).
    ep->split_mode = "tensor";
    ep->launch_args = {"-m", model_ref, "-sm", "tensor", "-ngl", "99", "-ts", "1,1"};
    ep->launch_args.push_back("--t4x2-tp-cache");
    ep->launch_args.push_back("1");
    ep->launch_args.push_back("-ot");
    ep->launch_args.push_back("token_embd\\.weight=CPU");
  } else if (!ep->has_spill) {
    // Full-VRAM: upstream llama_moe_cache rejects split-mode tensor + moe-cache-size,
    // and only caches CPU-offloaded experts; keep cache disabled entirely.
    ep->split_mode = ep->effective_p2p ? "tensor" : "layer";
    ep->launch_args = {"-m", model_ref, "--split-mode", ep->split_mode, "-ngl", "99", "-ts", "1,1"};
  } else {
    // Spilled experts: llama_moe_cache requires layer split + CPU-offloaded experts.
    ep->split_mode = "layer";
    ep->launch_args = {"-m", model_ref, "--split-mode", "layer", "-ngl", "99", "-ts", "1,1", "-cmoe",
                       "--moe-cache-size", std::to_string(ep->moe_cache_mib),
                       "--moe-cache-cpu-share", "0"};
  }
  ep->launch_args.insert(ep->launch_args.end(), sm75_flags.begin(), sm75_flags.end());

  if (cfg.t4x2_tp_cache == 1) {
    ep->env_vars = {
        {"T4X2_OBS_DIR", cfg.obs_dir},
        {"T4X2_OBS_LEVEL", cfg.profile},
        {"T4X2_TP_CACHE", "1"},
        {"T4X2_TP_CACHE_GUARD_MIB", std::to_string(ep->vram_guard_mib)},
        {"T4X2_RING_MIB", "256"},
        {"T4X2_OBS_MOE", "1"},
    };
    ep->pin_cap_mib = 0;
  } else {
    ep->env_vars = {
        {"T4X2_OBS_DIR", cfg.obs_dir},
        {"T4X2_OBS_LEVEL", cfg.profile},
        {"T4X2_RING_MIB", std::to_string(cfg.ring_mib)},
        {"T4X2_TP_CACHE", "0"},
    };
  }
  if (cfg.t4x2_tp_cache == 0 && ep->has_spill) {
    // Keep ring + pin <= 3072 MiB (hard cap <= 4096 MiB); 2048 MiB when ring <= 1024.
    ep->pin_cap_mib = std::min<int64_t>(2048, std::max<int64_t>(0, 3072 - cfg.ring_mib));
    ep->env_vars.emplace_back("T4X2_MOE_CACHE_ENABLE", "1");
    ep->env_vars.emplace_back("T4X2_PIN_CAP_MIB", std::to_string(ep->pin_cap_mib));
  } else {
    ep->pin_cap_mib = 0;
  }
  if (cfg.cap_vram_mib > 0) ep->env_vars.emplace_back("T4X2_VRAM_CAP_MIB", std::to_string(cfg.cap_vram_mib));
  if (ep->effective_p2p) {
    ep->env_vars.emplace_back("NCCL_P2P_LEVEL", "SYS");
    ep->env_vars.emplace_back("NCCL_SHM_DISABLE", "1");
  }
  std::vector<std::string> env_kv;
  std::string env_prefix;
  for (const auto& kv : ep->env_vars) {
    env_kv.push_back(kv.first + "=" + kv.second);
    env_prefix += kv.first + "=" + kv.second + " ";
  }
  ep->launch_command = env_prefix + "t4x2-llama-server " + join_args(ep->launch_args);

  JsonObject cellj;
  cellj.boolean("cap_mode", ep->cell.cap_mode)
      .i64("cap_vram_mib", cfg.cap_vram_mib)
      .i64("ring_mib", ep->cell.ring_mib)
      .i64("guard_mib_per_gpu", ep->cell.guard_mib_per_gpu)
      .dbl("fixed_vram_gib", ep->cell.fixed_vram_gib)
      .dbl("trunk_sharded_gib", ep->cell.trunk_sharded_gib)
      .dbl("trunk_mirrored_per_gpu_gib", ep->cell.trunk_mirrored_per_gpu_gib)
      .dbl("trunk_vram_gib", ep->cell.trunk_vram_gib)
      .dbl("routed_experts_gib", ep->cell.routed_experts_gib)
      .dbl("hot_routed_gib", ep->cell.hot_routed_gib)
      .dbl("spilled_routed_gib", ep->cell.spilled_routed_gib)
      .dbl("total_vram_gib", ep->cell.total_vram_gib)
      .dbl("budget_vram_mib_per_gpu", ep->cell.budget_vram_mib_per_gpu)
      .dbl("hot_routed_pct", ep->cell.hot_routed_pct)
      .dbl("ring_selected_gib", ep->cell.ring_selected_gib)
      .dbl("token_embedding_host_gib", ep->cell.token_embedding_host_gib)
      .dbl("host_ram_selected_gib", ep->cell.host_ram_selected_gib)
      .dbl("host_ram_min_gib", ep->cell.host_ram_min_gib)
      .dbl("host_ram_max_gib", ep->cell.host_ram_max_gib)
      .dbl("cgroup_headroom_min_gib", ep->cell.cgroup_headroom_min_gib)
      .dbl("cgroup_headroom_max_gib", ep->cell.cgroup_headroom_max_gib)
      .str_array("cold_pool_tensors", ep->cell.cold_pool_tensors);

  JsonObject planj;
  planj.str("arch", ep->desc->arch)
      .str("model", ep->oracle.model)
      .str("model_filename", ep->oracle.model_filename)
      .str("oracle_path", ep->oracle.path)
      .raw("model_integrity", integrity_json(ep->integrity).dump())
      .raw("capacity", cellj.dump())
      .boolean("cap_mode", ep->cell.cap_mode)
      .i64("cap_vram_mib", cfg.cap_vram_mib)
      .i64("ring_mib", cfg.ring_mib)
      .i32("ctx_size", ep->ctx_size)
      .boolean("spill_set_ok", true)
      .boolean("has_spill", ep->has_spill)
      .dbl("spilled_routed_gib", ep->cell.spilled_routed_gib)
      .i64("pin_cap_mib", ep->pin_cap_mib)
      .boolean("pinned_budget_ok", ep->pin_cap_mib + cfg.ring_mib <= 3072)
      .str_array("cold_pool_tensors", ep->cell.cold_pool_tensors)
      .i32("tp_degree", ep->desc->tp_ep.tp_degree)
      .i32("ep_degree", ep->desc->tp_ep.ep_degree)
      .i32("pp_degree", ep->transport_pp.pp_degree)
      .boolean("p2p_matrix", ep->effective_p2p)
      .str("p2p_mode", cfg.p2p_mode)
      .i32("t4x2_tp_cache", ep->t4x2_tp_cache)
      .i64("vram_guard_mib", ep->vram_guard_mib)
      .str("split_mode", ep->split_mode)
      .u64("moe_cache_mib", static_cast<uint64_t>(ep->moe_cache_mib))
      .str("transport_mode_tg", ep->transport_tg.mode)
      .str("transport_mode_pp", ep->transport_pp.mode)
      .str_array("launch_args", ep->launch_args)
      .str_array("env", env_kv)
      .str("launch_command", ep->launch_command);
  if (logger) logger->log_memory_plan(planj);
  return 0;
}

struct MoeObs {
  bool seen = false;
  int lines = 0;
  uint64_t hit_count = 0;      // global_hits (legacy: global_hit_count)
  uint64_t hit_bytes = 0;      // global_hit_bytes or derived from pct + miss bytes
  uint64_t miss_bytes = 0;     // h2d_miss_bytes
  double hit_pct_count = 0.0;  // reported global_hit_pct_count
  double hit_pct_bytes = 0.0;  // reported global_hit_pct_bytes
  double per_gpu[16] = {};
  int per_gpu_count = 0;
  double exposed_ms = 0.0;
  bool has_miss_count = false;
  uint64_t miss_count = 0;     // global_misses (legacy aliases)
  bool has_hit_pct_count = false;
  bool has_hit_pct_bytes = false;
  bool has_hit_bytes = false;
  uint64_t tg_hits = 0, tg_misses = 0, tg_miss_bytes = 0;
  uint64_t pp_hits = 0, pp_misses = 0, pp_miss_bytes = 0;
  uint64_t global_hits = 0, global_misses = 0;
  uint64_t cpu_experts = 0;
  // Live counters from the T4X2_OBS_MOE contract (Slice C producer).
  uint64_t sched_copy_misses = 0, sched_copy_miss_bytes = 0;
  uint64_t sync_counter = 0, graph_recapture_count = 0;
  uint64_t spilled_expert_cpu_fallback_count = 0, hot_eviction_on_miss_count = 0;
  bool has_sched_copy_misses = false;
  bool has_sync_counter = false, has_graph_recapture_count = false;
  bool has_spilled_expert_cpu_fallback_count = false, has_hot_eviction_on_miss_count = false;
  bool gguf_fd_closed = false;
  bool has_gguf_fd_closed = false;
  uint64_t gguf_post_boot_read_bytes = 0;
  bool has_gguf_post_boot_read_bytes = false;
  uint64_t pinned_mib = 0, cold_pool_mib = 0, hot_bank_mib = 0;
  bool has_pinned_mib = false, has_cold_pool_mib = false, has_hot_bank_mib = false;
};

double moe_count_hit_pct(const MoeObs& moe) {
  if (moe.has_hit_pct_count) return moe.hit_pct_count;
  if (moe.has_miss_count) {
    const uint64_t total = moe.hit_count + moe.miss_count;
    return total > 0 ? 100.0 * static_cast<double>(moe.hit_count) / static_cast<double>(total) : 0.0;
  }
  if (moe.hit_count == 0) return 0.0;
  if (moe.miss_bytes == 0) return 100.0;
  if (moe.hit_bytes > 0) {
    const double avg_hit_bytes = static_cast<double>(moe.hit_bytes) / static_cast<double>(moe.hit_count);
    const uint64_t miss_est = static_cast<uint64_t>(std::llround(static_cast<double>(moe.miss_bytes) / avg_hit_bytes));
    const uint64_t total = moe.hit_count + miss_est;
    return total > 0 ? 100.0 * static_cast<double>(moe.hit_count) / static_cast<double>(total) : 0.0;
  }
  return 0.0;
}

bool parse_moe_obs_line(const std::string& line, MoeObs* out) {
  const std::string marker = "T4X2_OBS_MOE";
  size_t pos = line.find(marker);
  if (pos == std::string::npos) return false;
  pos = line.find('{', pos + marker.size());
  if (pos == std::string::npos) return false;
  JsonValue root;
  size_t consumed = 0;
  std::string jerr;
  if (!parse_json_prefix(line, pos, &root, &consumed, &jerr)) return false;
  if (root.type != JsonValue::Type::Object) return false;
  uint64_t u = 0;
  double v = 0.0;
  auto get_u64 = [&](const std::string& key, uint64_t* dst) {
    if (root.get_u64(key, &u)) { *dst = u; return true; }
    return false;
  };
  // Split counters (current contract) + legacy global aliases.
  get_u64("tg_hits", &out->tg_hits);
  get_u64("tg_misses", &out->tg_misses);
  get_u64("tg_miss_bytes", &out->tg_miss_bytes);
  get_u64("pp_hits", &out->pp_hits);
  get_u64("pp_misses", &out->pp_misses);
  get_u64("pp_miss_bytes", &out->pp_miss_bytes);
  if (get_u64("global_hits", &out->global_hits)) {
    out->hit_count = out->global_hits;
  } else if (get_u64("global_hit_count", &out->global_hits)) {
    out->hit_count = out->global_hits;
  }
  if (get_u64("global_misses", &out->global_misses)) {
    out->has_miss_count = true;
    out->miss_count = out->global_misses;
  } else if (get_u64("global_miss_count", &out->global_misses) ||
             get_u64("misses", &out->global_misses) ||
             get_u64("global_miss_count_est", &out->global_misses)) {
    out->has_miss_count = true;
    out->miss_count = out->global_misses;
  }
  if (root.get_double("global_hit_pct_count", &v)) {
    out->has_hit_pct_count = true;
    out->hit_pct_count = v;
  }
  if (root.get_double("global_hit_pct_bytes", &v)) {
    out->has_hit_pct_bytes = true;
    out->hit_pct_bytes = v;
  }
  if (get_u64("global_hit_bytes", &out->hit_bytes)) out->has_hit_bytes = true;
  get_u64("h2d_miss_bytes", &out->miss_bytes);
  if (root.get_double("exposed_h2d_ms", &v)) out->exposed_ms = v;
  get_u64("cpu_experts", &out->cpu_experts);
  if (get_u64("sched_copy_misses", &out->sched_copy_misses)) out->has_sched_copy_misses = true;
  get_u64("sched_copy_miss_bytes", &out->sched_copy_miss_bytes);
  if (get_u64("sync_counter", &out->sync_counter)) out->has_sync_counter = true;
  if (get_u64("graph_recapture_count", &out->graph_recapture_count)) out->has_graph_recapture_count = true;
  if (get_u64("spilled_expert_cpu_fallback_count", &out->spilled_expert_cpu_fallback_count))
    out->has_spilled_expert_cpu_fallback_count = true;
  if (get_u64("hot_eviction_on_miss_count", &out->hot_eviction_on_miss_count))
    out->has_hot_eviction_on_miss_count = true;
  if (root.get_bool("gguf_fd_closed", &out->gguf_fd_closed)) out->has_gguf_fd_closed = true;
  if (get_u64("gguf_post_boot_read_bytes", &out->gguf_post_boot_read_bytes))
    out->has_gguf_post_boot_read_bytes = true;
  if (get_u64("pinned_mib", &out->pinned_mib)) out->has_pinned_mib = true;
  if (get_u64("cold_pool_mib", &out->cold_pool_mib)) out->has_cold_pool_mib = true;
  if (get_u64("hot_bank_mib", &out->hot_bank_mib)) out->has_hot_bank_mib = true;
  // Plain aliases emitted by t4x2_tp_moe_cache (hits/misses/h2d_miss_bytes).
  if (out->tg_hits == 0 && out->pp_hits == 0 && get_u64("hits", &out->tg_hits)) {}
  if (out->tg_misses == 0 && out->pp_misses == 0 && get_u64("misses", &out->tg_misses)) {}
  if (out->miss_bytes == 0) get_u64("h2d_miss_bytes", &out->miss_bytes);
  if (!out->has_hit_bytes && out->has_hit_pct_bytes) {
    const double pct = out->hit_pct_bytes;
    if (out->miss_bytes > 0 && pct > 0.0 && pct < 100.0) {
      out->hit_bytes = static_cast<uint64_t>(std::llround(
          static_cast<double>(out->miss_bytes) * pct / (100.0 - pct)));
    } else if (pct >= 100.0) {
      out->hit_bytes = out->miss_bytes;
    } else {
      out->hit_bytes = 0;
    }
  }
  const JsonValue* per_gpu = root.find("per_gpu_hit_pct");
  if (per_gpu && per_gpu->type == JsonValue::Type::Array) {
    int n = 0;
    for (const JsonValue& el : per_gpu->array_value) {
      if (el.type != JsonValue::Type::Number || n >= 16) break;
      out->per_gpu[n++] = el.number_value;
    }
    out->per_gpu_count = n;
  }
  out->seen = true;
  out->lines++;
  return true;
}

int run_backend(const ObsConfig& cfg, TelemetryLogger* logger, const EnginePlan& ep,
                int* child_pid_slot) {
  if (::access(cfg.exec_backend.c_str(), X_OK) != 0) {
    return log_engine_error(logger, "exec_backend", cfg.exec_backend,
                            "backend is not executable: " + cfg.exec_backend);
  }
  int pipefd[2];
  if (::pipe(pipefd) != 0) {
    return log_engine_error(logger, "exec_backend", cfg.exec_backend, std::string("pipe failed: ") + std::strerror(errno));
  }
  std::vector<std::string> all_args = ep.launch_args;
  all_args.insert(all_args.end(), cfg.backend_args.begin(), cfg.backend_args.end());
  pid_t pid = ::fork();
  if (pid < 0) {
    ::close(pipefd[0]); ::close(pipefd[1]);
    return log_engine_error(logger, "exec_backend", cfg.exec_backend, std::string("fork failed: ") + std::strerror(errno));
  }
  if (pid == 0) {
    ::close(pipefd[0]);
    ::dup2(pipefd[1], STDOUT_FILENO);
    ::dup2(pipefd[1], STDERR_FILENO);
    ::close(pipefd[1]);
    for (const auto& kv : ep.env_vars) ::setenv(kv.first.c_str(), kv.second.c_str(), 1);
    if (ep.t4x2_tp_cache == 1) ::unsetenv("GGML_CUDA_DISABLE_GRAPHS");
    std::vector<char*> argv;
    argv.push_back(const_cast<char*>(cfg.exec_backend.c_str()));
    for (const auto& a : all_args) argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);
    ::execv(cfg.exec_backend.c_str(), argv.data());
    std::fprintf(stderr, "t4x2-engine: execv %s failed: %s\n", cfg.exec_backend.c_str(), std::strerror(errno));
    ::_exit(127);
  }
  *child_pid_slot = static_cast<int>(pid);
  ::close(pipefd[1]);

  MoeObs moe;
  std::string pending;
  char buf[8192];
  for (;;) {
    ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
    if (n < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (n == 0) break;
    pending.append(buf, static_cast<size_t>(n));
    size_t nl = 0;
    while ((nl = pending.find('\n')) != std::string::npos) {
      std::string line = pending.substr(0, nl + 1);
      pending.erase(0, nl + 1);
      std::fwrite(line.data(), 1, line.size(), stdout);
      std::fflush(stdout);
      parse_moe_obs_line(line, &moe);
    }
  }
  if (!pending.empty()) {
    std::fwrite(pending.data(), 1, pending.size(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
    parse_moe_obs_line(pending, &moe);
  }
  ::close(pipefd[0]);

  int status = 0;
  pid_t wr = 0;
  do {
    wr = ::waitpid(pid, &status, 0);
  } while (wr < 0 && errno == EINTR);
  *child_pid_slot = -1;
  int exit_code = 0;
  if (wr < 0) {
    exit_code = 1;
  } else if (WIFEXITED(status)) {
    exit_code = WEXITSTATUS(status);
  } else if (WIFSIGNALED(status)) {
    exit_code = 128 + WTERMSIG(status);
  }

  const bool has_spill = ep.has_spill;
  bool telem_ok = moe.seen || !has_spill;
  if (moe.seen) {
    WaterfallTracker wf;
    const double reported_count_pct = moe_count_hit_pct(moe);
    wf.set_moe_obs_snapshot(StepPhase::TG, moe.hit_count, moe.hit_bytes, reported_count_pct,
                            moe.hit_pct_bytes, moe.per_gpu[0], moe.per_gpu[1], moe.miss_bytes);
    if (moe.has_sync_counter && moe.has_graph_recapture_count &&
        moe.has_spilled_expert_cpu_fallback_count && moe.has_hot_eviction_on_miss_count) {
      wf.set_live_counters(StepPhase::TG, moe.sync_counter, moe.graph_recapture_count,
                           moe.spilled_expert_cpu_fallback_count,
                           moe.hot_eviction_on_miss_count, moe.exposed_ms,
                           moe.sched_copy_misses, moe.sched_copy_miss_bytes,
                           moe.gguf_fd_closed, moe.gguf_post_boot_read_bytes);
    }
    const double exposed = std::max(0.0, moe.exposed_ms);
    const double nominal_ms = static_cast<double>(moe.miss_bytes) / kH2dBandwidthBytesPerSec * 1000.0;
    const double hidden = std::max(0.0, nominal_ms - exposed);
    wf.add_hidden_h2d(hidden);
    if (exposed > 0.0) {
      wf.add_bucket(WaterfallBucket::ExposedPcieH2d, exposed);
      wf.finalize(exposed);
    } else {
      wf.add_bucket(WaterfallBucket::Other, 0.001);
      wf.finalize(0.001);
    }
    JsonObject stepj = wf.to_step_profile_json(StepPhase::TG);
    stepj.u64("backend_exit_code", static_cast<uint64_t>(exit_code))
         .u64("moe_obs_lines", static_cast<uint64_t>(moe.lines))
         .u64("exposed_h2d_ms_scaled", static_cast<uint64_t>(std::llround(exposed * 1000.0)))
         .u64("tg_hits", moe.tg_hits)
         .u64("tg_misses", moe.tg_misses)
         .u64("tg_miss_bytes", moe.tg_miss_bytes)
         .u64("pp_hits", moe.pp_hits)
         .u64("pp_misses", moe.pp_misses)
         .u64("pp_miss_bytes", moe.pp_miss_bytes)
         .u64("global_hits", moe.hit_count)
         .u64("global_misses", moe.has_miss_count ? moe.miss_count : 0)
         .u64("cpu_experts", moe.cpu_experts)
         .u64("sched_copy_misses", moe.sched_copy_misses)
         .u64("sched_copy_miss_bytes", moe.sched_copy_miss_bytes)
         .u64("gguf_post_boot_read_bytes", moe.gguf_post_boot_read_bytes)
         .u64("pinned_mib", moe.pinned_mib)
         .u64("cold_pool_mib", moe.cold_pool_mib)
         .u64("hot_bank_mib", moe.hot_bank_mib)
         .u64("per_gpu_count", static_cast<uint64_t>(moe.per_gpu_count))
         .dbl("moe_exposed_h2d_ms", exposed);
    if (logger) logger->log_step_profile(stepj);
  } else if (has_spill) {
    log_engine_error(logger, "exec_backend", cfg.exec_backend,
                     "no T4X2_OBS_MOE telemetry lines captured from backend");
  }
  if (exit_code != 0) {
    log_engine_error(logger, "exec_backend", cfg.exec_backend,
                     "backend exited with code " + std::to_string(exit_code));
  }
  return (exit_code == 0 && telem_ok) ? 0 : 1;
}

std::string executable_sha256() {
  char exe[4096];
  ssize_t n = ::readlink("/proc/self/exe", exe, sizeof(exe) - 1);
  if (n <= 0) return "unknown";
  exe[n] = '\0';
  std::string hex;
  std::string err;
  if (!sha256_of_file(exe, &hex, &err)) return "unknown";
  return hex;
}

std::string env_or(const char* key, const std::string& fallback) {
  const char* v = std::getenv(key);
  return (v && *v) ? std::string(v) : fallback;
}

} // namespace

int main(int argc, char** argv) {
  CliResult parsed = obs::cli_parse(argc, argv);
  if (parsed.status == CliStatus::Help) {
    std::fputs(parsed.usage.c_str(), stdout);
    return 0;
  }
  if (parsed.status == CliStatus::Error) {
    std::fprintf(stderr, "t4x2-engine: %s\n", parsed.error.c_str());
    return 2;
  }
  const ObsConfig& cfg = parsed.cfg;
  if (!cfg.plan_only && cfg.exec_backend.empty()) {
    std::fprintf(stderr, "t4x2-engine: specify --plan-only or --exec-backend <path>\n");
    return 2;
  }

  std::error_code ec;
  std::filesystem::create_directories(cfg.obs_dir, ec);
  if (ec) {
    std::fprintf(stderr, "t4x2-engine: cannot create obs dir %s: %s\n", cfg.obs_dir.c_str(), ec.message().c_str());
    return 3;
  }
  std::filesystem::path jsonl_parent = std::filesystem::path(cfg.obs_jsonl).parent_path();
  if (!jsonl_parent.empty()) std::filesystem::create_directories(jsonl_parent, ec);

  TelemetryMeta meta;
  meta.git_sha = env_or("T4X2_GIT_SHA", env_or("GIT_SHA", "unknown"));
  meta.binary_sha256 = executable_sha256();
  TelemetryLogger logger(cfg.obs_jsonl, meta);
  std::string log_err;
  if (!logger.open(&log_err)) {
    std::fprintf(stderr, "t4x2-engine: %s\n", log_err.c_str());
    return 3;
  }

  TeardownGuard guard(&logger, std::make_unique<SystemTeardownMemorySource>());
  int child_pid = -1;
  guard.register_cleanup([&child_pid]() {
    if (child_pid > 0) {
      ::kill(static_cast<pid_t>(child_pid), SIGTERM);
      int st = 0;
      ::waitpid(static_cast<pid_t>(child_pid), &st, 0);
      child_pid = -1;
    }
  }, "stop_backend");
  guard.set_process_handlers(true);

  EnginePlan ep;
  int rc = prepare_plan(cfg, &logger, &ep);
  if (rc != 0) {
    guard.teardown("plan_failed");
    return rc;
  }

  if (cfg.plan_only) {
    std::printf("t4x2-engine plan-only OK\n");
    std::printf("  arch=%s model=%s cap_vram_mib=%d ring_mib=%d split_mode=%s moe_cache_mib=%lld p2p=%s\n",
                ep.desc->arch.c_str(), ep.oracle.model.c_str(), cfg.cap_vram_mib, cfg.ring_mib,
                ep.split_mode.c_str(), static_cast<long long>(ep.moe_cache_mib),
                ep.effective_p2p ? "true" : "false");
    std::printf("  t4x2_tp_cache=%d vram_guard_mib=%lld\n", ep.t4x2_tp_cache,
                static_cast<long long>(ep.vram_guard_mib));
    std::printf("  vram_total_gib=%.2f hot_routed_gib=%.2f spilled_routed_gib=%.2f spill_set_ok=true\n",
                ep.cell.total_vram_gib, ep.cell.hot_routed_gib, ep.cell.spilled_routed_gib);
    if (!ep.integrity.checked) {
      std::printf("  model_integrity=skipped (no --model-path; oracle size=%llu magic=%s sha256=%s)\n",
                  static_cast<unsigned long long>(ep.oracle.model_size_bytes),
                  ep.oracle.gguf_magic.c_str(), ep.oracle.model_sha256.c_str());
    } else {
      std::printf("  model_integrity=ok size=%llu magic=%s sha256=%s\n",
                  static_cast<unsigned long long>(ep.integrity.actual_size),
                  ep.integrity.actual_magic.c_str(),
                  ep.integrity.sha256_checked ? "verified" : "skipped(optional)");
    }
    std::printf("  obs_jsonl=%s\n", cfg.obs_jsonl.c_str());
    std::printf("  launch_command=%s\n", ep.launch_command.c_str());
    TeardownResult tr = guard.teardown("plan_only");
    if (!tr.ok) {
      std::fprintf(stderr, "t4x2-engine: teardown gate failed: %s\n", tr.error.c_str());
      return 4;
    }
    return 0;
  }

  rc = run_backend(cfg, &logger, ep, &child_pid);
  TeardownResult tr = guard.teardown("exec_backend");
  if (!tr.ok) {
    std::fprintf(stderr, "t4x2-engine: teardown gate failed: %s\n", tr.error.c_str());
    return 4;
  }
  return rc;
}
