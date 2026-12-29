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

// ---------- Compact SHA-256 (for optional --verify-sha256) ----------
class Sha256 {
 public:
  Sha256() { reset(); }
  void reset() {
    h_[0] = 0x6a09e667u; h_[1] = 0xbb67ae85u; h_[2] = 0x3c6ef372u; h_[3] = 0xa54ff53au;
    h_[4] = 0x510e527fu; h_[5] = 0x9b05688cu; h_[6] = 0x1f83d9abu; h_[7] = 0x5be0cd19u;
    len_ = 0; buf_len_ = 0;
  }
  void update(const uint8_t* data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
      buf_[buf_len_++] = data[i];
      if (buf_len_ == 64) {
        transform(buf_);
        buf_len_ = 0;
        len_ += 512;
      }
    }
  }
  std::string final_hex() {
    uint64_t bit_len = (len_ + static_cast<uint64_t>(buf_len_) * 8u);
    buf_[buf_len_++] = 0x80;
    if (buf_len_ > 56) {
      while (buf_len_ < 64) buf_[buf_len_++] = 0;
      transform(buf_);
      buf_len_ = 0;
    }
    while (buf_len_ < 56) buf_[buf_len_++] = 0;
    for (int i = 7; i >= 0; --i) buf_[buf_len_++] = static_cast<uint8_t>((bit_len >> (i * 8)) & 0xffu);
    transform(buf_);
    std::ostringstream ss;
    for (int i = 0; i < 8; ++i) ss << std::hex << std::setw(8) << std::setfill('0') << h_[i];
    return ss.str();
  }
 private:
  static uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }
  void transform(const uint8_t* block) {
    static const uint32_t k[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
             (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
             (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
             static_cast<uint32_t>(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
    uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
    for (int i = 0; i < 64; ++i) {
      uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      uint32_t ch = (e & f) ^ ((~e) & g);
      uint32_t t1 = h + S1 + ch + k[i] + w[i];
      uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t t2 = S0 + maj;
      h = g; g = f; f = e; e = d + t1;
      d = c; c = b; b = a; a = t1 + t2;
    }
    h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
    h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
  }
  uint32_t h_[8]{};
  uint64_t len_ = 0;
  uint8_t buf_[64]{};
  size_t buf_len_ = 0;
};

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

bool extract_json_string(const std::string& text, const std::string& key, std::string* out) {
  const std::string pat = "\"" + key + "\"";
  size_t pos = 0;
  while ((pos = text.find(pat, pos)) != std::string::npos) {
    size_t i = pos + pat.size();
    while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) ++i;
    if (i >= text.size() || text[i] != ':') { pos = i; continue; }
    ++i;
    while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) ++i;
    if (i >= text.size() || text[i] != '"') { pos = i; continue; }
    ++i;
    std::string val;
    while (i < text.size()) {
      char c = text[i++];
      if (c == '"') { *out = val; return true; }
      if (c == '\\' && i < text.size()) {
        char e = text[i++];
        if (e == 'n') val.push_back('\n');
        else if (e == 't') val.push_back('\t');
        else if (e == 'r') val.push_back('\r');
        else if (e == 'u' && i + 4 <= text.size()) i += 4;
        else val.push_back(e);
      } else {
        val.push_back(c);
      }
    }
    return false;
  }
  return false;
}

bool extract_json_number(const std::string& text, const std::string& key, double* out) {
  const std::string pat = "\"" + key + "\":";
  size_t pos = text.find(pat);
  if (pos == std::string::npos) return false;
  const char* p = text.c_str() + pos + pat.size();
  while (*p == ' ' || *p == '\t') ++p;
  char* end = nullptr;
  double v = std::strtod(p, &end);
  if (end == p) return false;
  *out = v;
  return true;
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
  OracleInfo o;
  o.path = path;
  if (!extract_json_string(text, "architecture", &o.architecture)) {
    if (err) *err = "oracle missing architecture: " + path;
    return false;
  }
  extract_json_string(text, "model", &o.model);
  extract_json_string(text, "model_filename", &o.model_filename);
  extract_json_string(text, "model_sha256", &o.model_sha256);
  std::string magic;
  if (extract_json_string(text, "gguf_magic", &magic) && !magic.empty()) o.gguf_magic = magic;
  double sz = 0.0;
  if (!extract_json_number(text, "model_size_bytes", &sz) || sz <= 0.0) {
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
    Sha256 sha;
    std::ifstream f(mi.path, std::ios::binary);
    std::vector<char> buf(1u << 20);
    while (f) {
      f.read(buf.data(), static_cast<std::streamsize>(buf.size()));
      std::streamsize n = f.gcount();
      if (n > 0) sha.update(reinterpret_cast<const uint8_t*>(buf.data()), static_cast<size_t>(n));
    }
    mi.actual_sha256 = sha.final_hex();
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
  caps.allreduce_per_block = 2;
  caps.gdp_allreduce_per_block = 0;
  caps.sm75_only = !ep->preflight.cuda.has_cuda ||
                   (ep->preflight.cuda.compute_major == 7 && ep->preflight.cuda.compute_minor == 5);
  try {
    ep->transport_tg = TransportSelector::select(caps, false);
    ep->transport_pp = TransportSelector::select(caps, true);
  } catch (const std::exception& e) {
    return log_engine_error(logger, "transport_select", ep->desc->arch, e.what());
  }

  ep->has_spill = ep->cell.spilled_routed_gib > 1e-9;
  const double total_routed_gib = ep->cell.hot_routed_gib + ep->cell.spilled_routed_gib;
  const double vram_headroom_mib = static_cast<double>(ep->cell.guard_mib_per_gpu) -
                                   ep->cell.budget_vram_mib_per_gpu;
  ep->moe_cache_mib = std::max<int64_t>(1, static_cast<int64_t>(std::llround(ep->cell.hot_routed_gib * 1024.0)));
  if (vram_headroom_mib < 512.0) {
    // Keep a small per-GPU-plus-ubatch safety margin when the planner is at the guard.
    ep->moe_cache_mib = std::max<int64_t>(0, ep->moe_cache_mib - 512);
  }
  const std::string model_ref = cfg.model_path.empty() ? ep->oracle.model_filename : cfg.model_path;
  const bool model_under_kaggle_input = model_ref.rfind("/kaggle/input/", 0) == 0;
  // -cmoe -lm none allocates all routed experts in anonymous heap RAM; keep it below
  // the 30 GiB cgroup ceiling only for <=22 GiB routed models on /kaggle/input (fuse.gcsfuse),
  // otherwise use mmap + O_DIRECT/DONTNEED (local overlayfs or >22 GiB routed).
  const bool use_mmap_load = (total_routed_gib > 22.0) || !model_under_kaggle_input;
  // Proven sm_75 runtime flags common to both regimes.
  const std::vector<std::string> sm75_flags = {"-t", "4", "-fa", "on", "-ctk", "f16", "-ctv", "f16",
                                               "-ub", "1024", "-b", "2048"};
  if (!ep->has_spill) {
    // Full-VRAM: upstream llama_moe_cache rejects split-mode tensor + moe-cache-size,
    // and only caches CPU-offloaded experts; keep cache disabled entirely.
    ep->split_mode = ep->effective_p2p ? "tensor" : "layer";
    ep->launch_args = {"-m", model_ref, "--split-mode", ep->split_mode, "-ngl", "99", "-ts", "1,1"};
  } else {
    // Spilled experts: llama_moe_cache requires layer split + CPU-offloaded experts.
    ep->split_mode = "layer";
    ep->launch_args = {"-m", model_ref, "--split-mode", "layer", "-ngl", "99", "-ts", "1,1", "-cmoe",
                       "--moe-cache-size", std::to_string(ep->moe_cache_mib),
                       "--moe-cache-cpu-share", "0", "-lm", use_mmap_load ? "mmap" : "none"};
  }
  ep->launch_args.insert(ep->launch_args.end(), sm75_flags.begin(), sm75_flags.end());

  ep->env_vars = {
      {"T4X2_OBS_DIR", cfg.obs_dir},
      {"T4X2_OBS_LEVEL", cfg.profile},
      {"T4X2_RING_MIB", std::to_string(cfg.ring_mib)},
      {"T4X2_DONTNEED", "1"},
  };
  if (ep->has_spill) {
    // Keep ring + pin <= 3072 MiB (hard cap <= 4096 MiB); 2048 MiB when ring <= 1024.
    ep->pin_cap_mib = std::min<int64_t>(2048, std::max<int64_t>(0, 3072 - cfg.ring_mib));
    ep->env_vars.emplace_back("T4X2_MOE_CACHE_ENABLE", "1");
    ep->env_vars.emplace_back("T4X2_PIN_CAP_MIB", std::to_string(ep->pin_cap_mib));
    ep->env_vars.emplace_back("LLAMA_MOE_CACHE_DIRECT_IO", use_mmap_load ? "1" : "0");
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
  std::string body = line.substr(pos);
  double v = 0.0;
  // C5 split counters (new format) + legacy global aliases.
  if (extract_json_number(body, "tg_hits", &v)) out->tg_hits = static_cast<uint64_t>(std::llround(v));
  if (extract_json_number(body, "tg_misses", &v)) out->tg_misses = static_cast<uint64_t>(std::llround(v));
  if (extract_json_number(body, "tg_miss_bytes", &v)) out->tg_miss_bytes = static_cast<uint64_t>(std::llround(v));
  if (extract_json_number(body, "pp_hits", &v)) out->pp_hits = static_cast<uint64_t>(std::llround(v));
  if (extract_json_number(body, "pp_misses", &v)) out->pp_misses = static_cast<uint64_t>(std::llround(v));
  if (extract_json_number(body, "pp_miss_bytes", &v)) out->pp_miss_bytes = static_cast<uint64_t>(std::llround(v));
  if (extract_json_number(body, "global_hits", &v)) {
    out->global_hits = static_cast<uint64_t>(std::llround(v));
    out->hit_count = out->global_hits;
  } else if (extract_json_number(body, "global_hit_count", &v)) {
    out->global_hits = static_cast<uint64_t>(std::llround(v));
    out->hit_count = out->global_hits;
  }
  if (extract_json_number(body, "global_misses", &v)) {
    out->global_misses = static_cast<uint64_t>(std::llround(v));
    out->has_miss_count = true;
    out->miss_count = out->global_misses;
  } else if (extract_json_number(body, "global_miss_count", &v) ||
             extract_json_number(body, "misses", &v) ||
             extract_json_number(body, "global_miss_count_est", &v)) {
    out->global_misses = static_cast<uint64_t>(std::llround(v));
    out->has_miss_count = true;
    out->miss_count = out->global_misses;
  }
  if (extract_json_number(body, "global_hit_pct_count", &v)) {
    out->has_hit_pct_count = true;
    out->hit_pct_count = v;
  }
  if (extract_json_number(body, "global_hit_pct_bytes", &v)) {
    out->has_hit_pct_bytes = true;
    out->hit_pct_bytes = v;
  }
  if (extract_json_number(body, "global_hit_bytes", &v)) {
    out->has_hit_bytes = true;
    out->hit_bytes = static_cast<uint64_t>(std::llround(v));
  }
  if (extract_json_number(body, "h2d_miss_bytes", &v)) out->miss_bytes = static_cast<uint64_t>(std::llround(v));
  if (extract_json_number(body, "exposed_h2d_ms", &v)) out->exposed_ms = v;
  if (extract_json_number(body, "cpu_experts", &v)) out->cpu_experts = static_cast<uint64_t>(std::llround(v));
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
  size_t p = body.find("\"per_gpu_hit_pct\"");
  if (p != std::string::npos) {
    p = body.find('[', p);
    if (p != std::string::npos) {
      const char* q = body.c_str() + p + 1;
      for (int i = 0; i < 16; ++i) {
        char* end = nullptr;
        const double pct = std::strtod(q, &end);
        if (end == q) break;
        out->per_gpu[i] = pct;
        out->per_gpu_count = i + 1;
        q = end;
        while (*q == ' ' || *q == '\t') ++q;
        if (*q == ',') {
          ++q;
          continue;
        }
        break;
      }
    }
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
  std::ifstream f(exe, std::ios::binary);
  if (!f.is_open()) return "unknown";
  Sha256 sha;
  std::vector<char> buf(1u << 16);
  while (f) {
    f.read(buf.data(), static_cast<std::streamsize>(buf.size()));
    std::streamsize got = f.gcount();
    if (got > 0) sha.update(reinterpret_cast<const uint8_t*>(buf.data()), static_cast<size_t>(got));
  }
  return sha.final_hex();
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
