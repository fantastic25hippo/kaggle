#include "cli.hpp"

#include <cerrno>
#include <cstdlib>
#include <limits>
#include <set>
#include <sstream>

extern char** environ;

namespace t4x2 {

namespace {

const char* kUsage =
    "t4x2-kaggle-engine observability options:\n"
    "  --obs-dir <path>          output directory for JSONL telemetry (required; T4X2_OBS_DIR)\n"
    "  --obs-jsonl <path>        JSONL path (default: <obs-dir>/obs.jsonl; T4X2_OBS_JSONL)\n"
    "  --dump-layer <id>         deterministic layer tensor dump target (T4X2_DUMP_LAYER)\n"
    "  --profile off|step|full   profiling level (default: off; T4X2_OBS_LEVEL)\n"
    "  --model <name>            model config name (T4X2_MODEL)\n"
    "  --cap-vram-mib <n>        total VRAM cap in MiB, 1..30720 (T4X2_VRAM_CAP_MIB)\n"
    "  --t4x2-tp-cache 0|1       v1 TP=2 cache on/off, default 1 (T4X2_TP_CACHE)\n"
    "  --ring-mib <n>            pinned staging ring MiB, 1..3072 hard cap (T4X2_RING_MIB)\n"
    "  --ctx-size <n>            context size in tokens, >= 512, default 4096 (T4X2_CTX_SIZE)\n"
    "  --p2p auto|on|off         P2P transport mode (default: auto; T4X2_P2P_MODE)\n"
    "  --parity-oracle <path>    parity oracle JSON path (T4X2_PARITY_ORACLE)\n"
    "  --model-path <path>       GGUF model file for size/magic/SHA-256 preflight (T4X2_MODEL_PATH)\n"
    "  --oracle-dir <path>       directory holding oracles/*.json (T4X2_ORACLE_DIR)\n"
    "  --verify-sha256           verify full model SHA-256 against oracle (T4X2_VERIFY_SHA256)\n"
    "  --plan-only               emit boot + memory_plan JSONL, print launch args, exit cleanly\n"
    "  --exec-backend <path>     spawn patched t4x2-llama-server/llama-server (T4X2_EXEC_BACKEND)\n"
    "  --backend-arg <arg>       extra arg appended to backend argv (repeatable)\n"
    "  --help                    show this message\n"
    "Unknown flags and unknown T4X2_* env vars fail loud (non-zero).\n";

const std::set<std::string>& known_env_keys() {
  static const std::set<std::string> keys = {
      "T4X2_OBS_DIR",    "T4X2_OBS_JSONL", "T4X2_DUMP_LAYER", "T4X2_OBS_LEVEL",
      "T4X2_MODEL",      "T4X2_VRAM_CAP_MIB", "T4X2_TP_CACHE", "T4X2_RING_MIB", "T4X2_CTX_SIZE", "T4X2_P2P_MODE",
      "T4X2_PARITY_ORACLE", "T4X2_MODEL_PATH", "T4X2_ORACLE_DIR",
      "T4X2_VERIFY_SHA256", "T4X2_PLAN_ONLY", "T4X2_EXEC_BACKEND",
      "T4X2_BACKEND_ARG"};
  return keys;
}

bool parse_bool_env(const std::string& v, bool* out) {
  if (v == "1" || v == "true" || v == "TRUE" || v == "on" || v == "ON") {
    *out = true;
    return true;
  }
  if (v == "0" || v == "false" || v == "FALSE" || v == "off" || v == "OFF") {
    *out = false;
    return true;
  }
  return false;
}

bool parse_int_strict(const std::string& s, long long* out) {
  if (s.empty()) return false;
  errno = 0;
  char* end = nullptr;
  long long v = std::strtoll(s.c_str(), &end, 10);
  if (errno != 0 || end == s.c_str() || *end != '\0') return false;
  *out = v;
  return true;
}

CliResult fail(const std::string& msg) {
  CliResult r;
  r.status = CliStatus::Error;
  r.error = msg;
  r.usage = kUsage;
  return r;
}

bool validate_and_finalize(ObsConfig* cfg, CliResult* r) {
  // Validate ring hard cap and range.
  if (cfg->ring_mib <= 0 || cfg->ring_mib > kObsRingHardCapMib) {
    *r = fail("invalid --ring-mib " + std::to_string(cfg->ring_mib) + ": must be in 1.." +
              std::to_string(kObsRingHardCapMib) + " (hard cap below 4096 MiB)");
    return false;
  }
  if (cfg->ctx_size < kObsCtxSizeMin) {
    *r = fail("invalid --ctx-size " + std::to_string(cfg->ctx_size) + ": must be >= " +
              std::to_string(kObsCtxSizeMin));
    return false;
  }
  if (cfg->cap_vram_mib < 0 || cfg->cap_vram_mib > kObsMaxTotalVramMib) {
    *r = fail("invalid --cap-vram-mib: must be in 1.." + std::to_string(kObsMaxTotalVramMib));
    return false;
  }
  if (cfg->t4x2_tp_cache != 0 && cfg->t4x2_tp_cache != 1) {
    *r = fail("invalid --t4x2-tp-cache " + std::to_string(cfg->t4x2_tp_cache) +
              ": expected 0|1");
    return false;
  }
  if (cfg->profile != "off" && cfg->profile != "step" && cfg->profile != "full") {
    *r = fail("invalid --profile '" + cfg->profile + "': expected off|step|full");
    return false;
  }
  if (cfg->p2p_mode != "auto" && cfg->p2p_mode != "on" && cfg->p2p_mode != "off") {
    *r = fail("invalid --p2p '" + cfg->p2p_mode + "': expected auto|on|off");
    return false;
  }
  if (cfg->obs_dir.empty()) {
    *r = fail("missing --obs-dir (or T4X2_OBS_DIR)");
    return false;
  }
  if (cfg->obs_jsonl.empty()) cfg->obs_jsonl = cfg->obs_dir + "/obs.jsonl";
  return true;
}

CliResult parse_impl(const std::vector<std::string>& args,
                     const std::vector<std::pair<std::string, std::string>>& env) {
  for (const auto& a : args) {
    if (a == "--help" || a == "-h") {
      CliResult r;
      r.status = CliStatus::Help;
      r.usage = kUsage;
      return r;
    }
  }

  ObsConfig cfg;

  auto set_tp_cache = [&](const std::string& val, const std::string& src, CliResult* r) -> bool {
    long long v = 0;
    if (!parse_int_strict(val, &v) || (v != 0 && v != 1)) {
      *r = fail("invalid " + src + " '" + val + "': --t4x2-tp-cache must be 0|1");
      return false;
    }
    cfg.t4x2_tp_cache = static_cast<int>(v);
    return true;
  };
  auto set_ring = [&](const std::string& val, const std::string& src, CliResult* r) -> bool {
    long long v = 0;
    if (!parse_int_strict(val, &v)) {
      *r = fail("invalid " + src + " '" + val + "': not an integer");
      return false;
    }
    if (v <= 0 || v > kObsRingHardCapMib) {
      *r = fail("invalid " + src + " " + val + ": ring_mib must be in 1.." +
                std::to_string(kObsRingHardCapMib) + " (hard cap below 4096 MiB)");
      return false;
    }
    cfg.ring_mib = static_cast<int>(v);
    return true;
  };
  auto set_cap = [&](const std::string& val, const std::string& src, CliResult* r) -> bool {
    long long v = 0;
    if (!parse_int_strict(val, &v)) {
      *r = fail("invalid " + src + " '" + val + "': cap-vram-mib is not an integer");
      return false;
    }
    if (v <= 0 || v > kObsMaxTotalVramMib) {
      *r = fail("invalid " + src + " " + val + ": cap_vram_mib must be in 1.." +
                std::to_string(kObsMaxTotalVramMib));
      return false;
    }
    cfg.cap_vram_mib = static_cast<int>(v);
    return true;
  };
  auto set_ctx_size = [&](const std::string& val, const std::string& src, CliResult* r) -> bool {
    long long v = 0;
    if (!parse_int_strict(val, &v)) {
      *r = fail("invalid " + src + " '" + val + "': ctx-size is not an integer");
      return false;
    }
    if (v < kObsCtxSizeMin || v > std::numeric_limits<int>::max()) {
      *r = fail("invalid " + src + " " + val + ": ctx_size must be >= " +
                std::to_string(kObsCtxSizeMin));
      return false;
    }
    cfg.ctx_size = static_cast<int>(v);
    return true;
  };

  // Environment first (CLI overrides).
  for (const auto& kv : env) {
    const std::string& key = kv.first;
    const std::string& val = kv.second;
    if (key.rfind("T4X2_", 0) != 0) continue;
    if (!known_env_keys().count(key)) {
      return fail("unknown environment variable " + key);
    }
    CliResult tmp;
    if (key == "T4X2_OBS_DIR") {
      if (val.empty()) return fail("T4X2_OBS_DIR is empty");
      cfg.obs_dir = val;
      } else if (key == "T4X2_OBS_JSONL") {
      if (val.empty()) return fail("T4X2_OBS_JSONL is empty");
      cfg.obs_jsonl = val;
      } else if (key == "T4X2_DUMP_LAYER") {
      cfg.dump_layer = val;
    } else if (key == "T4X2_OBS_LEVEL") {
      cfg.profile = val;
    } else if (key == "T4X2_MODEL") {
      cfg.model = val;
    } else if (key == "T4X2_VRAM_CAP_MIB") {
      if (!set_cap(val, key, &tmp)) return tmp;
    } else if (key == "T4X2_TP_CACHE") {
      if (!set_tp_cache(val, key, &tmp)) return tmp;
    } else if (key == "T4X2_RING_MIB") {
      if (!set_ring(val, key, &tmp)) return tmp;
    } else if (key == "T4X2_CTX_SIZE") {
      if (!set_ctx_size(val, key, &tmp)) return tmp;
    } else if (key == "T4X2_P2P_MODE") {
      cfg.p2p_mode = val;
    } else if (key == "T4X2_PARITY_ORACLE") {
      cfg.parity_oracle = val;
    } else if (key == "T4X2_MODEL_PATH") {
      cfg.model_path = val;
    } else if (key == "T4X2_ORACLE_DIR") {
      cfg.oracle_dir = val;
    } else if (key == "T4X2_VERIFY_SHA256") {
      if (!parse_bool_env(val, &cfg.verify_sha256)) {
        return fail("invalid T4X2_VERIFY_SHA256 '" + val + "'");
      }
    } else if (key == "T4X2_PLAN_ONLY") {
      if (!parse_bool_env(val, &cfg.plan_only)) {
        return fail("invalid T4X2_PLAN_ONLY '" + val + "'");
      }
    } else if (key == "T4X2_EXEC_BACKEND") {
      cfg.exec_backend = val;
    } else if (key == "T4X2_BACKEND_ARG") {
      cfg.backend_args.push_back(val);
    }
  }

  for (size_t i = 0; i < args.size(); ++i) {
    std::string arg = args[i];
    std::string name = arg;
    std::string value;
    bool has_inline_value = false;
    size_t eq = arg.find('=');
    if (arg.rfind("--", 0) == 0 && eq != std::string::npos) {
      name = arg.substr(0, eq);
      value = arg.substr(eq + 1);
      has_inline_value = true;
    }
    auto need_value = [&](std::string* out) -> bool {
      if (has_inline_value) {
        *out = value;
        return true;
      }
      if (i + 1 >= args.size()) return false;
      *out = args[++i];
      return true;
    };
    CliResult tmp;
    if (name == "--obs-dir") {
      std::string v;
      if (!need_value(&v)) return fail("missing value for --obs-dir");
      if (v.empty()) return fail("--obs-dir is empty");
      cfg.obs_dir = v;
      } else if (name == "--obs-jsonl") {
      std::string v;
      if (!need_value(&v)) return fail("missing value for --obs-jsonl");
      if (v.empty()) return fail("--obs-jsonl is empty");
      cfg.obs_jsonl = v;
      } else if (name == "--dump-layer") {
      std::string v;
      if (!need_value(&v)) return fail("missing value for --dump-layer");
      cfg.dump_layer = v;
    } else if (name == "--profile") {
      std::string v;
      if (!need_value(&v)) return fail("missing value for --profile");
      cfg.profile = v;
    } else if (name == "--model") {
      std::string v;
      if (!need_value(&v)) return fail("missing value for --model");
      cfg.model = v;
    } else if (name == "--cap-vram-mib") {
      std::string v;
      if (!need_value(&v)) return fail("missing value for --cap-vram-mib");
      if (!set_cap(v, "--cap-vram-mib", &tmp)) return tmp;
    } else if (name == "--t4x2-tp-cache") {
      std::string v;
      if (!need_value(&v)) return fail("missing value for --t4x2-tp-cache");
      if (!set_tp_cache(v, "--t4x2-tp-cache", &tmp)) return tmp;
    } else if (name == "--ring-mib") {
      std::string v;
      if (!need_value(&v)) return fail("missing value for --ring-mib");
      if (!set_ring(v, "--ring-mib", &tmp)) return tmp;
    } else if (name == "--ctx-size") {
      std::string v;
      if (!need_value(&v)) return fail("missing value for --ctx-size");
      if (!set_ctx_size(v, "--ctx-size", &tmp)) return tmp;
    } else if (name == "--p2p") {
      std::string v;
      if (!need_value(&v)) return fail("missing value for --p2p");
      cfg.p2p_mode = v;
    } else if (name == "--parity-oracle") {
      std::string v;
      if (!need_value(&v)) return fail("missing value for --parity-oracle");
      cfg.parity_oracle = v;
    } else if (name == "--model-path") {
      std::string v;
      if (!need_value(&v)) return fail("missing value for --model-path");
      if (v.empty()) return fail("--model-path is empty");
      cfg.model_path = v;
    } else if (name == "--oracle-dir") {
      std::string v;
      if (!need_value(&v)) return fail("missing value for --oracle-dir");
      if (v.empty()) return fail("--oracle-dir is empty");
      cfg.oracle_dir = v;
    } else if (name == "--verify-sha256") {
      if (has_inline_value) return fail("--verify-sha256 does not take a value");
      cfg.verify_sha256 = true;
    } else if (name == "--plan-only") {
      if (has_inline_value) return fail("--plan-only does not take a value");
      cfg.plan_only = true;
    } else if (name == "--exec-backend") {
      std::string v;
      if (!need_value(&v)) return fail("missing value for --exec-backend");
      if (v.empty()) return fail("--exec-backend is empty");
      cfg.exec_backend = v;
    } else if (name == "--backend-arg") {
      std::string v;
      if (!need_value(&v)) return fail("missing value for --backend-arg");
      cfg.backend_args.push_back(v);
    } else if (!name.empty() && name[0] == '-') {
      return fail("unknown flag " + name);
    } else {
      return fail("unexpected positional argument '" + arg + "'");
    }
  }


  CliResult r;
  if (!validate_and_finalize(&cfg, &r)) return r;
  r.status = CliStatus::Ok;
  r.cfg = cfg;
  r.usage = kUsage;
  return r;
}

}  // namespace

const std::string& cli_usage() {
  static const std::string usage(kUsage);
  return usage;
}

CliResult cli_parse_args(const std::vector<std::string>& args,
                         const std::vector<std::pair<std::string, std::string>>& env) {
  return parse_impl(args, env);
}

CliResult cli_parse(int argc, const char* const* argv, char* const* envp) {
  std::vector<std::string> args;
  for (int i = 1; i < argc; ++i) args.emplace_back(argv[i] ? argv[i] : "");
  std::vector<std::pair<std::string, std::string>> env;
  if (envp) {
    for (char* const* e = envp; *e; ++e) {
      std::string s(*e);
      size_t eq = s.find('=');
      if (eq == std::string::npos) {
        env.emplace_back(s, "");
      } else {
        env.emplace_back(s.substr(0, eq), s.substr(eq + 1));
      }
    }
  }
  return parse_impl(args, env);
}

CliResult cli_parse(int argc, const char* const* argv) {
  return cli_parse(argc, argv, environ);
}

}  // namespace t4x2
