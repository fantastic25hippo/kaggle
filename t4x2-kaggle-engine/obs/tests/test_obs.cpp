// Failing-first Pillar 0 obs/ tests. No external test framework dependencies.
#include "cli.hpp"
#include "cuda_guard.hpp"
#include "layer_tap.hpp"
#include "preflight.hpp"
#include "telemetry.hpp"
#include "waterfall.hpp"

#include <array>
#include <atomic>
#include <cmath>
#include <algorithm>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <sys/resource.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace t4x2;

static int g_checks = 0;
static int g_failures = 0;

#define CHECK_TRUE(cond)                                                           \
  do {                                                                             \
    ++g_checks;                                                                    \
    if (!(cond)) {                                                                 \
      ++g_failures;                                                                \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
    }                                                                              \
  } while (0)

#define CHECK_EQ_INT(a, b)                                                         \
  do {                                                                             \
    ++g_checks;                                                                    \
    long long _a = static_cast<long long>(a);                                      \
    long long _b = static_cast<long long>(b);                                      \
    if (_a != _b) {                                                                \
      ++g_failures;                                                                \
      std::fprintf(stderr, "FAIL %s:%d: %s == %s (%lld vs %lld)\n", __FILE__,      \
                   __LINE__, #a, #b, _a, _b);                                      \
    }                                                                              \
  } while (0)

static bool approx(double a, double b, double tol = 1e-9) {
  return std::fabs(a - b) <= tol * std::max(1.0, std::max(std::fabs(a), std::fabs(b)));
}

static bool contains(const std::string& hay, const std::string& needle) {
  return hay.find(needle) != std::string::npos;
}

struct TempDir {
  std::filesystem::path path;
  explicit TempDir(const std::string& tag) {
    static int counter = 0;
    path = std::filesystem::temp_directory_path() /
           ("t4x2_obs_test_" + std::to_string(static_cast<long>(getpid())) + "_" + tag + "_" +
            std::to_string(counter++));
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
    std::filesystem::create_directories(path);
  }
  ~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

static void write_file(const std::filesystem::path& p, const std::string& content) {
  std::filesystem::create_directories(p.parent_path());
  std::ofstream f(p, std::ios::binary | std::ios::trunc);
  f << content;
}

static std::string read_file(const std::filesystem::path& p) {
  std::ifstream f(p, std::ios::binary);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

static std::vector<std::string> read_lines(const std::filesystem::path& p) {
  std::vector<std::string> lines;
  std::ifstream f(p);
  std::string line;
  while (std::getline(f, line)) {
    if (!line.empty()) lines.push_back(line);
  }
  return lines;
}

// Minimal strict JSON validator (objects, arrays, strings, numbers, literals).
struct JsonValidator {
  const std::string& s;
  size_t i = 0;
  std::string err;

  explicit JsonValidator(const std::string& in) : s(in) {}

  void ws() {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
  }
  bool fail(const std::string& why) {
    if (err.empty()) err = why + " at " + std::to_string(i);
    return false;
  }
  bool value() {
    ws();
    if (i >= s.size()) return fail("unexpected end");
    char c = s[i];
    if (c == '{') return object();
    if (c == '[') return array();
    if (c == '"') return string();
    if (c == 't') return literal("true");
    if (c == 'f') return literal("false");
    if (c == 'n') return literal("null");
    if (c == '-' || (c >= '0' && c <= '9')) return number();
    return fail("unexpected char");
  }
  bool literal(const char* lit) {
    size_t n = std::strlen(lit);
    if (s.compare(i, n, lit) != 0) return fail("bad literal");
    i += n;
    return true;
  }
  bool string() {
    if (s[i] != '"') return fail("expected quote");
    ++i;
    while (i < s.size()) {
      unsigned char c = static_cast<unsigned char>(s[i++]);
      if (c == '"') return true;
      if (c < 0x20) return fail("raw control char in string");
      if (c == '\\') {
        if (i >= s.size()) return fail("dangling escape");
        char e = s[i++];
        if (e == '"' || e == '\\' || e == '/' || e == 'b' || e == 'f' || e == 'n' || e == 'r' ||
            e == 't') {
          continue;
        }
        if (e == 'u') {
          if (i + 4 > s.size()) return fail("bad unicode escape");
          for (int k = 0; k < 4; ++k) {
            char h = s[i++];
            bool hex = (h >= '0' && h <= '9') || (h >= 'a' && h <= 'f') || (h >= 'A' && h <= 'F');
            if (!hex) return fail("bad unicode hex");
          }
          continue;
        }
        return fail("bad escape");
      }
    }
    return fail("unterminated string");
  }
  bool number() {
    if (s[i] == '-') ++i;
    if (i >= s.size() || s[i] < '0' || s[i] > '9') return fail("bad number");
    if (s[i] == '0') {
      ++i;
    } else {
      while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    }
    if (i < s.size() && s[i] == '.') {
      ++i;
      if (i >= s.size() || s[i] < '0' || s[i] > '9') return fail("bad fraction");
      while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    }
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
      ++i;
      if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
      if (i >= s.size() || s[i] < '0' || s[i] > '9') return fail("bad exponent");
      while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    }
    return true;
  }
  bool array() {
    ++i;
    ws();
    if (i < s.size() && s[i] == ']') {
      ++i;
      return true;
    }
    while (true) {
      if (!value()) return false;
      ws();
      if (i >= s.size()) return fail("unterminated array");
      if (s[i] == ',') {
        ++i;
        continue;
      }
      if (s[i] == ']') {
        ++i;
        return true;
      }
      return fail("bad array separator");
    }
  }
  bool object() {
    ++i;
    ws();
    if (i < s.size() && s[i] == '}') {
      ++i;
      return true;
    }
    while (true) {
      if (i >= s.size() || s[i] != '"') return fail("object key must be string");
      if (!string()) return false;
      ws();
      if (i >= s.size() || s[i] != ':') return fail("expected colon");
      ++i;
      if (!value()) return false;
      ws();
      if (i >= s.size()) return fail("unterminated object");
      if (s[i] == ',') {
        ++i;
        continue;
      }
      if (s[i] == '}') {
        ++i;
        return true;
      }
      return fail("bad object separator");
    }
  }
  bool validate() {
    if (!value()) return false;
    ws();
    if (i != s.size()) return false;
    return true;
  }
};

static bool valid_json(const std::string& s, std::string* why = nullptr) {
  JsonValidator v(s);
  bool ok = v.validate();
  if (!ok && why) *why = v.err;
  return ok;
}

static double json_number(const std::string& line, const std::string& key, double fallback = -1e300) {
  std::string pat = "\"" + key + "\":";
  size_t pos = line.find(pat);
  if (pos == std::string::npos) return fallback;
  const char* p = line.c_str() + pos + pat.size();
  char* end = nullptr;
  double v = std::strtod(p, &end);
  if (end == p) return fallback;
  return v;
}

static int64_t json_int(const std::string& line, const std::string& key, int64_t fallback = -1) {
  double d = json_number(line, key, static_cast<double>(fallback));
  return static_cast<int64_t>(d);
}

static void test_cli() {
  using Env = std::vector<std::pair<std::string, std::string>>;
  // --help succeeds and documents the canonical flag surface.
  {
    CliResult r = cli_parse_args({"--help"}, Env{});
    CHECK_TRUE(r.status == CliStatus::Help);
    CHECK_TRUE(r.error.empty());
    CHECK_TRUE(contains(r.usage, "--obs-dir"));
    CHECK_TRUE(contains(r.usage, "--ring-mib"));
    CHECK_TRUE(contains(r.usage, "--cap-vram-mib"));
    CHECK_TRUE(contains(r.usage, "--p2p"));
    CHECK_TRUE(contains(r.usage, "--dump-layer"));
  }
  // Unknown flags, positional args, missing values, and unknown T4X2_* env vars fail loud.
  {
    CliResult r = cli_parse_args({"--obs-dir", "/tmp/o", "--bogus", "1"}, Env{});
    CHECK_TRUE(r.status == CliStatus::Error);
    CHECK_TRUE(contains(r.error, "bogus") || contains(r.error, "unknown"));
  }
  {
    CliResult r = cli_parse_args({"--obs-dir", "/tmp/o", "positional"}, Env{});
    CHECK_TRUE(r.status == CliStatus::Error);
  }
  {
    CliResult r = cli_parse_args({"--obs-dir"}, Env{});
    CHECK_TRUE(r.status == CliStatus::Error);
  }
  {
    CliResult r = cli_parse_args({}, Env{{"T4X2_NOT_A_REAL_FLAG", "1"}, {"T4X2_OBS_DIR", "/tmp/o"}});
    CHECK_TRUE(r.status == CliStatus::Error);
    CHECK_TRUE(contains(r.error, "T4X2_NOT_A_REAL_FLAG"));
  }
  // Missing obs dir fails loud.
  {
    CliResult r = cli_parse_args({"--profile", "step"}, Env{});
    CHECK_TRUE(r.status == CliStatus::Error);
    CHECK_TRUE(contains(r.error, "obs") || contains(r.error, "obs-dir"));
  }
  // Ring hard cap is 3,072 MiB (below 4,096 MiB).
  {
    CliResult r = cli_parse_args({"--obs-dir", "/tmp/o", "--ring-mib", "4096"}, Env{});
    CHECK_TRUE(r.status == CliStatus::Error);
    CHECK_TRUE(contains(r.error, "ring"));
    CliResult r2 = cli_parse_args({"--obs-dir", "/tmp/o", "--ring-mib", "3073"}, Env{});
    CHECK_TRUE(r2.status == CliStatus::Error);
    CliResult r3 = cli_parse_args({"--obs-dir", "/tmp/o", "--ring-mib", "3072"}, Env{});
    CHECK_TRUE(r3.status == CliStatus::Ok);
    CHECK_EQ_INT(r3.cfg.ring_mib, 3072);
    CliResult r4 = cli_parse_args({}, Env{{"T4X2_OBS_DIR", "/tmp/o"}, {"T4X2_RING_MIB", "3073"}});
    CHECK_TRUE(r4.status == CliStatus::Error);
  }
  // Invalid --cap-vram-mib rejected (non-numeric, zero, negative, above 2x15360 MiB).
  for (const char* bad : {"abc", "0", "-1", "30721", "20000x"}) {
    CliResult r = cli_parse_args({"--obs-dir", "/tmp/o", "--cap-vram-mib", bad}, Env{});
    CHECK_TRUE(r.status == CliStatus::Error);
    CHECK_TRUE(contains(r.error, "cap"));
  }
  // --t4x2-tp-cache: default 1, space and = forms, env form, invalid values fail loud.
  {
    CliResult def = cli_parse_args({"--obs-dir", "/tmp/o"}, Env{});
    CHECK_TRUE(def.status == CliStatus::Ok);
    CHECK_EQ_INT(def.cfg.t4x2_tp_cache, 1);
    CliResult sp = cli_parse_args({"--obs-dir", "/tmp/o", "--t4x2-tp-cache", "0"}, Env{});
    CHECK_TRUE(sp.status == CliStatus::Ok);
    CHECK_EQ_INT(sp.cfg.t4x2_tp_cache, 0);
    CliResult eq = cli_parse_args({"--obs-dir", "/tmp/o", "--t4x2-tp-cache=1"}, Env{});
    CHECK_TRUE(eq.status == CliStatus::Ok);
    CHECK_EQ_INT(eq.cfg.t4x2_tp_cache, 1);
    CliResult envr = cli_parse_args({}, Env{{"T4X2_OBS_DIR", "/tmp/o"}, {"T4X2_TP_CACHE", "0"}});
    CHECK_TRUE(envr.status == CliStatus::Ok);
    CHECK_EQ_INT(envr.cfg.t4x2_tp_cache, 0);
    for (const char* bad : {"2", "-1", "yes", "x"}) {
      CliResult r = cli_parse_args({"--obs-dir", "/tmp/o", "--t4x2-tp-cache", bad}, Env{});
      CHECK_TRUE(r.status == CliStatus::Error);
      CHECK_TRUE(contains(r.error, "tp-cache"));
    }
    CHECK_TRUE(contains(def.usage, "--t4x2-tp-cache"));
  }
  // Invalid enum/range values.
  {
    CHECK_TRUE(cli_parse_args({"--obs-dir", "/tmp/o", "--profile", "weird"}, Env{}).status ==
               CliStatus::Error);
    CHECK_TRUE(cli_parse_args({"--obs-dir", "/tmp/o", "--p2p", "maybe"}, Env{}).status ==
               CliStatus::Error);
    CHECK_TRUE(cli_parse_args({"--obs-dir", "/tmp/o", "--ring-mib", "-5"}, Env{}).status ==
               CliStatus::Error);
  }
  // Full CLI parse and 1:1 env mapping.
  {
    CliResult cli = cli_parse_args({"--obs-dir", "/tmp/obsA", "--obs-jsonl", "/tmp/obsA/x.jsonl",
                                    "--dump-layer", "layer_7", "--profile", "full", "--model",
                                    "qwen36", "--cap-vram-mib", "20000", "--ring-mib", "1536",
                                    "--p2p", "off", "--parity-oracle", "/tmp/oracle.json"},
                                   Env{});
    CHECK_TRUE(cli.status == CliStatus::Ok);
    CHECK_TRUE(cli.error.empty());
    CHECK_TRUE(cli.cfg.obs_dir == "/tmp/obsA");
    CHECK_TRUE(cli.cfg.obs_jsonl == "/tmp/obsA/x.jsonl");
    CHECK_TRUE(cli.cfg.dump_layer == "layer_7");
    CHECK_TRUE(cli.cfg.profile == "full");
    CHECK_TRUE(cli.cfg.model == "qwen36");
    CHECK_EQ_INT(cli.cfg.cap_vram_mib, 20000);
    CHECK_EQ_INT(cli.cfg.ring_mib, 1536);
    CHECK_TRUE(cli.cfg.p2p_mode == "off");
    CHECK_TRUE(cli.cfg.parity_oracle == "/tmp/oracle.json");

    Env env{{"T4X2_OBS_DIR", "/tmp/obsA"},
            {"T4X2_OBS_JSONL", "/tmp/obsA/x.jsonl"},
            {"T4X2_DUMP_LAYER", "layer_7"},
            {"T4X2_OBS_LEVEL", "full"},
            {"T4X2_MODEL", "qwen36"},
            {"T4X2_VRAM_CAP_MIB", "20000"},
            {"T4X2_RING_MIB", "1536"},
            {"T4X2_P2P_MODE", "off"},
            {"T4X2_PARITY_ORACLE", "/tmp/oracle.json"},
            {"UNRELATED_ENV", "ignored"}};
    CliResult from_env = cli_parse_args({}, env);
    CHECK_TRUE(from_env.status == CliStatus::Ok);
    CHECK_TRUE(from_env.cfg.obs_dir == cli.cfg.obs_dir);
    CHECK_TRUE(from_env.cfg.obs_jsonl == cli.cfg.obs_jsonl);
    CHECK_TRUE(from_env.cfg.dump_layer == cli.cfg.dump_layer);
    CHECK_TRUE(from_env.cfg.profile == cli.cfg.profile);
    CHECK_TRUE(from_env.cfg.model == cli.cfg.model);
    CHECK_EQ_INT(from_env.cfg.cap_vram_mib, cli.cfg.cap_vram_mib);
    CHECK_EQ_INT(from_env.cfg.ring_mib, cli.cfg.ring_mib);
    CHECK_TRUE(from_env.cfg.p2p_mode == cli.cfg.p2p_mode);
    CHECK_TRUE(from_env.cfg.parity_oracle == cli.cfg.parity_oracle);

    // CLI overrides env when both are provided.
    CliResult override_r = cli_parse_args({"--ring-mib", "1024"}, Env{{"T4X2_OBS_DIR", "/tmp/obsA"}, {"T4X2_RING_MIB", "2048"}});
    CHECK_TRUE(override_r.status == CliStatus::Ok);
    CHECK_EQ_INT(override_r.cfg.ring_mib, 1024);
    // Default obs_jsonl derives from obs_dir.
    CHECK_TRUE(override_r.cfg.obs_jsonl == "/tmp/obsA/obs.jsonl");
  }
}

static void test_telemetry() {
  TempDir td("telemetry");
  std::filesystem::path jsonl = td.path / "obs.jsonl";
  TelemetryLogger logger(jsonl.string(), TelemetryMeta{"deadbeef", std::string(64, 'a')});
  std::string err;
  CHECK_TRUE(logger.open(&err));
  CHECK_TRUE(err.empty());
  CHECK_TRUE(logger.is_open());

  JsonObject boot;
  boot.str("arch", "sm_75").str("note", "boot\ttab \"quoted\" slash\\ line\nnext\001ctrl");
  CHECK_TRUE(logger.log_boot(boot));
  JsonObject plan;
  plan.str("cell", "nemochonk").i64("vram_bytes", 123).boolean("spill_set_ok", true)
      .dbl("ring_mib", 1280.0).u64_array("free", {1, 2});
  CHECK_TRUE(logger.log_memory_plan(plan));
  JsonObject step;
  step.str("phase", "tg").raw("buckets", "{\"trunk\":1.0}").dbl("wall_ms", 12.5);
  CHECK_TRUE(logger.log_step_profile(step));
  JsonObject parity;
  parity.str("oracle", "qwen36").i64("matched", 64).boolean("ok", true);
  CHECK_TRUE(logger.log_parity_check(parity));
  // Secret-looking fields must never be emitted; token-looking values are scrubbed.
  JsonObject errj;
  errj.i64("code", 2).str("name", "cudaErrorMemoryAllocation").str("string", "out of memory")
      .str("op", "cudaMalloc").str("context", "scratch")
      .str("api_key", "supersecret-123").str("context_extra", "token ghp_abcdefghijklmnopqrstuvwxyz");
  CHECK_TRUE(logger.log_error(errj));

  auto lines = read_lines(jsonl);
  CHECK_EQ_INT(lines.size(), 5);
  const char* events[5] = {"boot", "memory_plan", "step_profile", "parity_check", "error"};
  int64_t prev_ts = -1;
  for (size_t i = 0; i < lines.size(); ++i) {
    std::string why;
    CHECK_TRUE(valid_json(lines[i], &why));
    if (!valid_json(lines[i])) std::fprintf(stderr, "invalid json line %zu: %s\n", i, why.c_str());
    CHECK_TRUE(contains(lines[i], std::string("\"event\":\"") + events[i] + "\""));
    CHECK_TRUE(contains(lines[i], "\"git_sha\":\"deadbeef\""));
    CHECK_TRUE(contains(lines[i], "\"binary_sha256\":\"" + std::string(64, 'a') + "\""));
    int64_t ts = json_int(lines[i], "ts_ns");
    CHECK_TRUE(ts > 0);
    CHECK_TRUE(ts > prev_ts);
    prev_ts = ts;
  }
  CHECK_TRUE(contains(lines[0], "\\\"quoted\\\""));
  CHECK_TRUE(contains(lines[0], "slash\\\\"));
  CHECK_TRUE(contains(lines[0], "line\\nnext"));
  CHECK_TRUE(contains(lines[0], "\\t"));
  CHECK_TRUE(contains(lines[0], "\\u0001"));
  CHECK_TRUE(!contains(lines[4], "supersecret-123"));
  CHECK_TRUE(!contains(lines[4], "api_key"));
  CHECK_TRUE(!contains(lines[4], "ghp_abcdefghijklmnopqrstuvwxyz"));
  CHECK_TRUE(contains(lines[4], "\"code\":2"));
  CHECK_TRUE(contains(lines[4], "cudaErrorMemoryAllocation"));
  CHECK_TRUE(contains(lines[4], "\"string\":\"out of memory\""));
  CHECK_TRUE(contains(lines[4], "\"op\":\"cudaMalloc\""));
  CHECK_TRUE(contains(lines[4], "\"context\":\"scratch\""));
  CHECK_EQ_INT(logger.records(), 5);

  // Unwritable path fails gracefully, never throws or crashes.
  TelemetryLogger bad((td.path / "missing_dir" / "obs.jsonl").string(), TelemetryMeta{"x", "y"});
  std::string bad_err;
  CHECK_TRUE(!bad.open(&bad_err));
  CHECK_TRUE(!bad_err.empty());
  CHECK_TRUE(!bad.log_boot(JsonObject{}));
}

struct MockCudaProbe : CudaProbe {
  CudaProbeResult result;
  CudaProbeResult probe() const override { return result; }
};

static CudaProbeResult good_cuda() {
  CudaProbeResult r;
  r.ok = true;
  r.has_cuda = true;
  r.device_count = 2;
  r.driver_version = "535.104.05";
  r.cuda_runtime_version = 12020;
  r.compute_major = 7;
  r.compute_minor = 5;
  for (int g = 0; g < 2; ++g) {
    r.total_vram_bytes[g] = 15360ull * 1024 * 1024;
    r.free_vram_bytes[g] = (g == 0 ? 10240ull : 9216ull) * 1024 * 1024;
    r.ecc_enabled[g] = true;
    r.ecc_mode[g] = "enabled";
  }
  for (int a = 0; a < 2; ++a)
    for (int b = 0; b < 2; ++b) r.p2p_matrix[a][b] = true;
  r.pinned_cap_bytes = 4096ull * 1024 * 1024;
  return r;
}

static void write_cgroup(const std::filesystem::path& cg, bool with_peak = true) {
  write_file(cg / "memory.max", "32212254720\n");
  write_file(cg / "memory.current", "123456789\n");
  if (with_peak) write_file(cg / "memory.peak", "987654321\n");
  write_file(cg / "memory.events",
             "low 0\nhigh 0\nmax 0\noom 0\noom_kill 0\noom_group_kill 0\n");
}

static void write_proc(const std::filesystem::path& proc) {
  write_file(proc / "self" / "status", "Name:\ttest\nVmHWM:\t 1048576 kB\nVmRSS:\t 524288 kB\n");
  write_file(proc / "meminfo",
             "MemTotal:       65536000 kB\nCached:          1048576 kB\n"
             "SReclaimable:     524288 kB\nShmem:            262144 kB\n");
}

static void test_preflight() {
  TempDir td("preflight");
  auto cg = td.path / "cgroup";
  auto proc = td.path / "proc";
  write_cgroup(cg, true);
  write_proc(proc);

  auto probe = std::make_shared<MockCudaProbe>();
  probe->result = good_cuda();
  PreflightOptions opts;
  opts.cgroup_dir = cg.string();
  opts.proc_dir = proc.string();
  opts.ring_mib = 1280;
  opts.cap_vram_mib = 20000;
  PreflightProbe pp(opts, probe);
  PreflightReport rep = pp.run();

  CHECK_TRUE(rep.ok);
  CHECK_TRUE(rep.error.empty());
  CHECK_TRUE(rep.cgroup.has_memory_max);
  CHECK_TRUE(!rep.cgroup.memory_max_unlimited);
  CHECK_EQ_INT(rep.cgroup.memory_max_bytes, 32212254720LL);
  CHECK_EQ_INT(rep.cgroup.memory_current_bytes, 123456789);
  CHECK_EQ_INT(rep.cgroup.memory_peak_bytes, 987654321);
  CHECK_TRUE(!rep.cgroup.peak_from_fallback);
  CHECK_EQ_INT(rep.cgroup.oom_kill, 0);
  CHECK_TRUE(rep.oom_kill_zero);
  CHECK_TRUE(rep.cuda.has_cuda);
  CHECK_EQ_INT(rep.cuda.device_count, 2);
  CHECK_EQ_INT(rep.cuda.compute_major, 7);
  CHECK_EQ_INT(rep.cuda.compute_minor, 5);
  CHECK_TRUE(rep.cuda.p2p_matrix[0][0] && rep.cuda.p2p_matrix[0][1] &&
             rep.cuda.p2p_matrix[1][0] && rep.cuda.p2p_matrix[1][1]);
  CHECK_TRUE(rep.p2p_matrix_valid);
  CHECK_TRUE(rep.cuda.ecc_enabled[0]);
  CHECK_TRUE(rep.cuda.ecc_mode[1] == "enabled");
  CHECK_EQ_INT(rep.cuda.free_vram_bytes[0], 10240ull * 1024 * 1024);
  CHECK_EQ_INT(rep.cuda.free_vram_bytes[1], 9216ull * 1024 * 1024);
  CHECK_EQ_INT(rep.cuda.pinned_cap_bytes, 4096ull * 1024 * 1024);
  CHECK_TRUE(rep.pinned_cap_ok);
  CHECK_TRUE(rep.ring_ok);
  CHECK_TRUE(rep.cap_vram_ok);
  rlimit rl{};
  CHECK_EQ_INT(getrlimit(RLIMIT_MEMLOCK, &rl), 0);
  uint64_t expected_soft = (rl.rlim_cur == RLIM_INFINITY) ? ~0ull : static_cast<uint64_t>(rl.rlim_cur);
  CHECK_EQ_INT(rep.rlimit_memlock_soft_bytes, expected_soft);

  std::string js = rep.to_json().dump();
  CHECK_TRUE(valid_json(js));
  CHECK_TRUE(contains(js, "\"p2p_matrix\":[[true,true],[true,true]]"));
  CHECK_TRUE(contains(js, "\"ecc_mode\":[\"enabled\",\"enabled\"]"));
  CHECK_TRUE(contains(js, "\"oom_kill\":0"));
  CHECK_TRUE(contains(js, "\"pinned_cap_bytes\":4294967296"));
  CHECK_TRUE(contains(js, "\"ok\":true"));

  // Fallback when memory.peak is absent: VmHWM + /proc/meminfo page-cache delta.
  {
    auto cg2 = td.path / "cgroup_nopeak";
    auto proc2 = td.path / "proc2";
    write_cgroup(cg2, false);
    write_proc(proc2);
    PreflightOptions o2 = opts;
    o2.cgroup_dir = cg2.string();
    o2.proc_dir = proc2.string();
    o2.page_cache_baseline_bytes = 0;
    PreflightReport r2 = PreflightProbe(o2, probe).run();
    CHECK_TRUE(r2.ok);
    CHECK_TRUE(!r2.cgroup.has_memory_peak);
    CHECK_TRUE(r2.cgroup.peak_from_fallback);
    const uint64_t vhwm = 1048576ull * 1024;
    const uint64_t pagecache = (1048576ull + 524288ull - 262144ull) * 1024;
    CHECK_EQ_INT(r2.cgroup.vm_hwm_bytes, vhwm);
    CHECK_EQ_INT(r2.cgroup.meminfo_page_cache_bytes, pagecache);
    CHECK_EQ_INT(r2.cgroup.page_cache_delta_bytes, pagecache);
    CHECK_EQ_INT(r2.cgroup.memory_peak_bytes, vhwm + pagecache);
    // Baseline subtraction.
    PreflightOptions o2b = o2;
    o2b.page_cache_baseline_bytes = pagecache;
    PreflightReport r2b = PreflightProbe(o2b, probe).run();
    CHECK_EQ_INT(r2b.cgroup.page_cache_delta_bytes, 0);
    CHECK_EQ_INT(r2b.cgroup.memory_peak_bytes, vhwm);
  }

  // Fail loud on oom_kill != 0.
  {
    auto cg3 = td.path / "cgroup_oom";
    write_cgroup(cg3, true);
    write_file(cg3 / "memory.events", "low 0\nhigh 0\nmax 0\noom 1\noom_kill 1\n");
    PreflightOptions o3 = opts;
    o3.cgroup_dir = cg3.string();
    PreflightReport r3 = PreflightProbe(o3, probe).run();
    CHECK_TRUE(!r3.ok);
    CHECK_TRUE(!r3.oom_kill_zero);
    CHECK_EQ_INT(r3.cgroup.oom_kill, 1);
    CHECK_TRUE(contains(r3.error, "oom_kill"));
  }

  // Pinned cap assertion: mock > 4,096 MiB fails.
  {
    auto p2 = std::make_shared<MockCudaProbe>();
    p2->result = good_cuda();
    p2->result.pinned_cap_bytes = 8192ull * 1024 * 1024;
    PreflightReport r4 = PreflightProbe(opts, p2).run();
    CHECK_TRUE(!r4.ok);
    CHECK_TRUE(!r4.pinned_cap_ok);
    CHECK_TRUE(contains(r4.error, "pinned"));
  }

  // Ring assertion (hard cap <= 3,072 MiB) at preflight level too.
  {
    PreflightOptions o5 = opts;
    o5.ring_mib = 3073;
    PreflightReport r5 = PreflightProbe(o5, probe).run();
    CHECK_TRUE(!r5.ok);
    CHECK_TRUE(!r5.ring_ok);
  }

  // Probe failure propagates and fails loud.
  {
    auto p6 = std::make_shared<MockCudaProbe>();
    p6->result = good_cuda();
    p6->result.ok = false;
    p6->result.error = "cuda init failed";
    PreflightReport r6 = PreflightProbe(opts, p6).run();
    CHECK_TRUE(!r6.ok);
    CHECK_TRUE(contains(r6.error, "cuda init failed"));
  }

  // p2p false matrix is reported faithfully and still boots (Regime C).
  {
    auto p7 = std::make_shared<MockCudaProbe>();
    p7->result = good_cuda();
    for (int a = 0; a < 2; ++a)
      for (int b = 0; b < 2; ++b) p7->result.p2p_matrix[a][b] = false;
    PreflightReport r7 = PreflightProbe(opts, p7).run();
    CHECK_TRUE(r7.ok);
    CHECK_TRUE(!r7.cuda.p2p_matrix[0][0] && !r7.cuda.p2p_matrix[1][1]);
    CHECK_TRUE(contains(r7.to_json().dump(), "\"p2p_matrix\":[[false,false],[false,false]]"));
  }

  // Cap above physical total fails.
  {
    PreflightOptions o8 = opts;
    o8.cap_vram_mib = 30721;
    PreflightReport r8 = PreflightProbe(o8, probe).run();
    CHECK_TRUE(!r8.ok);
    CHECK_TRUE(!r8.cap_vram_ok);
  }

#ifndef T4X2_ENABLE_CUDA
  {
    SystemCudaProbe sys;
    CudaProbeResult sr = sys.probe();
    CHECK_TRUE(sr.ok);
    CHECK_TRUE(!sr.has_cuda);
    CHECK_EQ_INT(sr.device_count, 0);
  }
#endif
}

static void test_waterfall() {
  {
    WaterfallTracker w;
    w.add_bucket(WaterfallBucket::Trunk, 40.0);
    w.add_bucket(WaterfallBucket::ResidentExperts, 25.0);
    w.add_bucket(WaterfallBucket::PeerComm, 5.0);
    w.add_bucket(WaterfallBucket::ExposedPcieH2d, 3.0);
    w.add_bucket(WaterfallBucket::CpuLaunchSync, 2.0);
    w.add_bucket(WaterfallBucket::Other, 24.7);
    w.add_hidden_h2d(7.5);
    std::string err;
    CHECK_TRUE(w.finalize(100.0, &err));
    CHECK_TRUE(err.empty());
    CHECK_TRUE(w.invariant_ok());
    // Residue (0.3 ms, <= 0.5%) folds into `other`; hidden H2D is never a bucket.
    CHECK_TRUE(approx(w.bucket_ms(WaterfallBucket::Other), 25.0, 1e-12));
    CHECK_TRUE(approx(w.sum_buckets_ms(), 100.0, 1e-12));
    CHECK_TRUE(approx(w.hidden_h2d_ms(), 7.5, 1e-12));
    CHECK_TRUE(approx(std::fabs(w.sum_buckets_ms() - w.wall_ms()) / w.wall_ms(), 0.0, 1e-12));
    CHECK_TRUE(w.bucket_ms(WaterfallBucket::Trunk) == 40.0);
  }
  // Exactly at 0.5% tolerance passes.
  {
    WaterfallTracker w;
    w.add_bucket(WaterfallBucket::Trunk, 99.5);
    CHECK_TRUE(w.finalize(100.0));
    CHECK_TRUE(w.invariant_ok());
    CHECK_TRUE(approx(w.other_ms(), 0.5, 1e-12));
  }
  // 0.6% residue breaches the invariant and fails loud.
  {
    WaterfallTracker w;
    w.add_bucket(WaterfallBucket::Trunk, 60.0);
    w.add_bucket(WaterfallBucket::ResidentExperts, 30.0);
    w.add_bucket(WaterfallBucket::Other, 8.0);
    std::string err;
    CHECK_TRUE(!w.finalize(100.0, &err));
    CHECK_TRUE(!w.invariant_ok());
    CHECK_TRUE(contains(err, "waterfall") || contains(err, "tolerance"));
    CHECK_TRUE(contains(err, "0.5") || contains(err, "0.005"));
  }
  // Buckets summing above wall_ms breach the invariant.
  {
    WaterfallTracker w;
    w.add_bucket(WaterfallBucket::Trunk, 60.0);
    w.add_bucket(WaterfallBucket::ResidentExperts, 41.0);
    std::string err;
    CHECK_TRUE(!w.finalize(100.0, &err));
    CHECK_TRUE(!w.invariant_ok());
    CHECK_TRUE(!err.empty());
  }
  // Invalid wall time fails loud; negative bucket rejected.
  {
    WaterfallTracker w;
    w.add_bucket(WaterfallBucket::Trunk, 10.0);
    CHECK_TRUE(!w.finalize(0.0));
    CHECK_TRUE(!w.invariant_ok());
    WaterfallTracker w2;
    CHECK_TRUE(!w2.add_bucket(WaterfallBucket::Trunk, -1.0));
    CHECK_TRUE(!w2.add_bucket(WaterfallBucket::Trunk, std::nan("")));
  }
  // Separate pp/tg cache hit telemetry.
  {
    WaterfallTracker w;
    const auto& z = w.cache(StepPhase::PP);
    CHECK_TRUE(approx(WaterfallTracker::hit_pct_count(z), 0.0, 1e-12));
    CHECK_TRUE(approx(WaterfallTracker::hit_pct_bytes(z), 0.0, 1e-12));
    CHECK_TRUE(approx(WaterfallTracker::per_gpu_hit_pct(z, 0), 0.0, 1e-12));
    CHECK_TRUE(approx(WaterfallTracker::per_gpu_hit_pct(z, 1), 0.0, 1e-12));

    w.record_cache_access(StepPhase::PP, 0, 1000, true);
    w.record_cache_access(StepPhase::PP, 0, 500, false);
    w.record_cache_access(StepPhase::PP, 1, 250, true);
    w.record_cache_access(StepPhase::TG, 1, 64, false);
    const auto& pp = w.cache(StepPhase::PP);
    const auto& tg = w.cache(StepPhase::TG);
    CHECK_EQ_INT(pp.expert_access_count, 3);
    CHECK_EQ_INT(pp.expert_hit_count, 2);
    CHECK_EQ_INT(pp.expert_access_bytes, 1750);
    CHECK_EQ_INT(pp.expert_hit_bytes, 1250);
    CHECK_EQ_INT(pp.h2d_miss_bytes, 500);
    CHECK_EQ_INT(pp.per_gpu_access_count[0], 2);
    CHECK_EQ_INT(pp.per_gpu_hit_count[0], 1);
    CHECK_EQ_INT(pp.per_gpu_access_count[1], 1);
    CHECK_EQ_INT(pp.per_gpu_hit_count[1], 1);
    CHECK_TRUE(approx(WaterfallTracker::hit_pct_count(pp), 100.0 * 2.0 / 3.0, 1e-9));
    CHECK_TRUE(approx(WaterfallTracker::hit_pct_bytes(pp), 100.0 * 1250.0 / 1750.0, 1e-9));
    CHECK_TRUE(approx(WaterfallTracker::per_gpu_hit_pct(pp, 0), 50.0, 1e-9));
    CHECK_TRUE(approx(WaterfallTracker::per_gpu_hit_pct(pp, 1), 100.0, 1e-9));
    CHECK_EQ_INT(tg.expert_access_count, 1);
    CHECK_EQ_INT(tg.expert_hit_count, 0);
    CHECK_EQ_INT(tg.h2d_miss_bytes, 64);
    CHECK_TRUE(approx(WaterfallTracker::hit_pct_count(tg), 0.0, 1e-12));
    CHECK_TRUE(approx(WaterfallTracker::per_gpu_hit_pct(tg, 1), 0.0, 1e-12));

    w.cache_mut(StepPhase::TG).hot_eviction_on_miss_count = 0;
    w.cache_mut(StepPhase::TG).spilled_expert_cpu_fallback_count = 0;
    w.cache_mut(StepPhase::TG).graph_recapture_count = 0;
    w.cache_mut(StepPhase::TG).sync_counter = 0;

    w.add_bucket(WaterfallBucket::Trunk, 99.0);
    w.add_bucket(WaterfallBucket::Other, 0.7);
    CHECK_TRUE(w.finalize(100.0));
    std::string js = w.to_step_profile_json(StepPhase::PP).dump();
    CHECK_TRUE(valid_json(js));
    CHECK_TRUE(contains(js, "\"phase\":\"pp\""));
    CHECK_TRUE(contains(js, "\"invariant_ok\":true"));
    CHECK_TRUE(contains(js, "\"buckets\":{"));
    CHECK_TRUE(contains(js, "\"trunk\":99"));
    CHECK_TRUE(contains(js, "\"hidden_h2d_ms\":0"));
    CHECK_TRUE(contains(js, "\"global_hit_pct_count\":66.6666666667"));
    CHECK_TRUE(contains(js, "\"global_hit_pct_bytes\":71.4285714286"));
    CHECK_TRUE(contains(js, "\"per_gpu_hit_pct\":[50,100]"));
    CHECK_TRUE(contains(js, "\"h2d_miss_bytes\":500"));
    // Unwired live counters must not masquerade as measured zeros.
    CHECK_TRUE(contains(js, "\"counters_wired\":false"));
    CHECK_TRUE(contains(js, "\"hot_eviction_on_miss_count\":null"));
    CHECK_TRUE(contains(js, "\"spilled_expert_cpu_fallback_count\":null"));
    CHECK_TRUE(contains(js, "\"graph_recapture_count\":null"));
    CHECK_TRUE(contains(js, "\"sync_counter\":null"));
    CHECK_TRUE(approx(json_number(js, "global_hit_pct_count"), 66.6666667, 1e-6));

    std::string js_tg = w.to_step_profile_json(StepPhase::TG).dump();
    CHECK_TRUE(contains(js_tg, "\"phase\":\"tg\""));
    CHECK_TRUE(valid_json(js_tg));
    CHECK_TRUE(contains(js_tg, "\"h2d_miss_bytes\":64"));
    CHECK_TRUE(contains(js_tg, "\"per_gpu_hit_pct\":[0,0]"));
  }
}

static TensorStats stats_of(const std::vector<float>& v) {
  return LayerTap::compute_stats(v.data(), v.size());
}

struct CbCtx {
  int calls = 0;
  int layer = -1;
  size_t count = 0;
};

extern "C" int test_eval_cb(void* user_data, int layer, const float* data, size_t count,
                            t4x2_layer_tap_result_t* out) {
  CbCtx* ctx = static_cast<CbCtx*>(user_data);
  if (ctx) {
    ctx->calls++;
    ctx->layer = layer;
    ctx->count = count;
  }
  return t4x2_layer_tap_eval_cb(nullptr, layer, data, count, out);
}

static void test_layer_tap() {
  // Exact L2/max_abs/NaN/Inf/first8 stats.
  {
    std::vector<float> data = {1.0f, -2.0f, 3.0f, -4.0f, 0.5f, 2.5f, -0.25f, 8.0f, 9.0f};
    TensorStats s = stats_of(data);
    double sumsq = 0.0;
    for (float x : data) sumsq += static_cast<double>(x) * static_cast<double>(x);
    CHECK_TRUE(approx(s.l2, std::sqrt(sumsq), 1e-12));
    CHECK_TRUE(approx(s.max_abs, 9.0, 1e-12));
    CHECK_EQ_INT(s.nan_count, 0);
    CHECK_EQ_INT(s.inf_count, 0);
    CHECK_EQ_INT(s.count, data.size());
    for (int i = 0; i < 8; ++i) CHECK_TRUE(s.first8[i] == data[static_cast<size_t>(i)]);
    CHECK_TRUE(!LayerTap::has_nonfinite(s));
  }
  // Short tensors pad first8 with zeros.
  {
    std::vector<float> data = {1.5f, -2.5f, 3.5f};
    TensorStats s = stats_of(data);
    CHECK_TRUE(s.first8[0] == 1.5f && s.first8[2] == 3.5f);
    for (int i = 3; i < 8; ++i) CHECK_TRUE(s.first8[i] == 0.0f);
  }
  // NaN / Inf detection and fail-loud compare.
  {
    std::vector<float> ref(8, 1.0f);
    std::vector<float> nan_data = ref;
    nan_data[2] = std::nanf("");
    LayerTap tap(3, ResidencyClass::Spilled);
    LayerTapResult r = tap.evaluate(nan_data.data(), ref.data(), ref.size());
    CHECK_TRUE(!r.ok);
    CHECK_EQ_INT(r.stats.nan_count, 1);
    CHECK_EQ_INT(r.stats.inf_count, 0);
    CHECK_TRUE(LayerTap::has_nonfinite(r.stats));
    CHECK_TRUE(contains(r.error, "non-finite") || contains(r.error, "NaN"));

    std::vector<float> inf_data = ref;
    inf_data[5] = std::numeric_limits<float>::infinity();
    LayerTapResult ri = tap.evaluate(inf_data.data(), ref.data(), ref.size());
    CHECK_TRUE(!ri.ok);
    CHECK_EQ_INT(ri.stats.inf_count, 1);
    CHECK_TRUE(contains(ri.error, "non-finite") || contains(ri.error, "Inf"));

    std::vector<float> ref_nan = ref;
    ref_nan[0] = std::nanf("");
    LayerTapResult rr = tap.evaluate(ref.data(), ref_nan.data(), ref.size());
    CHECK_TRUE(!rr.ok);
    CHECK_TRUE(contains(rr.error, "reference") || contains(rr.error, "non-finite"));
  }
  // Numeric bounds: relative_L2 <= 1e-2, max_abs <= 1e-3 resident / <= 5e-2 spilled.
  {
    std::vector<float> ref(16);
    for (int i = 0; i < 16; ++i) ref[static_cast<size_t>(i)] = static_cast<float>(i + 1);
    LayerTap tap(4, ResidencyClass::Resident);
    LayerTapResult exact = tap.evaluate(ref.data(), ref.data(), ref.size());
    CHECK_TRUE(exact.ok);
    CHECK_TRUE(approx(exact.relative_l2, 0.0, 1e-12));
    CHECK_TRUE(approx(exact.max_abs_diff, 0.0, 1e-12));
    CHECK_TRUE(approx(exact.stats.max_abs, 16.0, 1e-12));
    CHECK_TRUE(approx(exact.max_abs_limit, 1e-3, 1e-12));
    CHECK_TRUE(approx(exact.relative_l2_limit, 1e-2, 1e-12));
    CHECK_EQ_INT(exact.layer, 4);

    // +0.0005 diff: passes resident (<=1e-3) and spilled.
    std::vector<float> small = ref;
    small[7] += 0.0005f;
    LayerTapResult rs = tap.compare(small.data(), ref.data(), ref.size(), ResidencyClass::Resident);
    CHECK_TRUE(rs.ok);
    CHECK_TRUE(approx(rs.max_abs_diff, 0.0005, 1e-3));
    CHECK_TRUE(rs.relative_l2 <= 1e-2);

    // +0.002 diff: passes spilled (<=5e-2) but fails resident max_abs bound.
    std::vector<float> med = ref;
    med[7] += 0.002f;
    LayerTapResult rm = tap.compare(med.data(), ref.data(), ref.size(), ResidencyClass::Resident);
    CHECK_TRUE(!rm.ok);
    CHECK_TRUE(contains(rm.error, "max_abs"));
    LayerTapResult rms = tap.compare(med.data(), ref.data(), ref.size(), ResidencyClass::Spilled);
    CHECK_TRUE(rms.ok);
    CHECK_TRUE(approx(rms.max_abs_limit, 5e-2, 1e-12));

    // +0.06 diff: breaches spilled max_abs bound too.
    std::vector<float> big = ref;
    big[0] += 0.06f;
    LayerTapResult rb = tap.compare(big.data(), ref.data(), ref.size(), ResidencyClass::Spilled);
    CHECK_TRUE(!rb.ok);
    CHECK_TRUE(contains(rb.error, "max_abs"));

    // Uniform 0.04 offset over high-magnitude ref: max_abs_diff=0.04 <= 5e-2 but relative_L2 > 1e-2.
    std::vector<float> ones(100, 1.0f);
    std::vector<float> off(100, 1.04f);
    LayerTapResult rrel = tap.compare(off.data(), ones.data(), off.size(), ResidencyClass::Spilled);
    CHECK_TRUE(!rrel.ok);
    CHECK_TRUE(rrel.relative_l2 > 1e-2);
    CHECK_TRUE(rrel.max_abs_diff <= 5e-2 + 1e-7);
    CHECK_TRUE(contains(rrel.error, "relative_L2"));

    // Exact relative_L2 check: ref all 1.0 (n=100 => L2=10), delta uniform 0.01 => diff L2=0.1 => 0.01.
    std::vector<float> delta(100, 1.01f);
    LayerTapResult rex = tap.compare(delta.data(), ones.data(), delta.size(), ResidencyClass::Spilled);
    CHECK_TRUE(rex.ok);
    CHECK_TRUE(approx(rex.relative_l2, 0.01, 1e-4));
    CHECK_TRUE(approx(rex.max_abs_diff, 0.01, 1e-4));

    // Empty/mismatched inputs fail loud.
    LayerTapResult re = tap.compare(ref.data(), ref.data(), 0, ResidencyClass::Spilled);
    CHECK_TRUE(!re.ok);
    CHECK_TRUE(contains(re.error, "empty"));
  }
  // Deterministic dump and C-ABI eval callback hook.
  {
    TempDir td("tap");
    std::vector<float> data = {0.5f, -1.25f, 2.0f, 0.0f, 3.5f, -4.0f, 1.0f, 2.0f};
    LayerTap tap(7, ResidencyClass::Spilled);
    LayerTapResult res = tap.evaluate(data.data(), data.data(), data.size());
    CHECK_TRUE(res.ok);
    CHECK_TRUE(res.stats.first8[1] == -1.25f);
    CHECK_TRUE(res.stats.first8[7] == 2.0f);
    std::string err;
    auto p1 = td.path / "dump1.txt";
    auto p2 = td.path / "dump2.txt";
    CHECK_TRUE(tap.write_dump(p1.string(), res, &err));
    CHECK_TRUE(tap.write_dump(p2.string(), res, &err));
    std::string c1 = read_file(p1);
    std::string c2 = read_file(p2);
    CHECK_TRUE(!c1.empty());
    CHECK_TRUE(c1 == c2);
    CHECK_TRUE(contains(c1, "\"layer\":7"));
    CHECK_TRUE(contains(c1, "\"first8\":[0.5,-1.25,2,0,3.5,-4,1,2]"));
    CHECK_TRUE(valid_json(c1.substr(0, c1.find('\n'))));
    // Dump is byte-identical across recomputation (deterministic).
    LayerTapResult res2 = tap.evaluate(data.data(), data.data(), data.size());
    auto p3 = td.path / "dump3.txt";
    CHECK_TRUE(tap.write_dump(p3.string(), res2, &err));
    CHECK_TRUE(read_file(p3) == c1);
    // Non-finite result cannot be dumped.
    std::vector<float> bad = data;
    bad[0] = std::nanf("");
    LayerTapResult res_bad = tap.evaluate(bad.data(), data.data(), data.size());
    CHECK_TRUE(!res_bad.ok);
    CHECK_TRUE(!tap.write_dump((td.path / "bad.txt").string(), res_bad, &err));
    CHECK_TRUE(!err.empty());

    // Direct C-ABI callback.
    t4x2_layer_tap_result_t out{};
    CHECK_EQ_INT(t4x2_layer_tap_eval_cb(nullptr, 9, data.data(), data.size(), &out), 0);
    CHECK_EQ_INT(out.layer, 9);
    CHECK_EQ_INT(out.ok, 1);
    CHECK_EQ_INT(out.nan_count, 0);
    CHECK_TRUE(approx(out.l2, res.stats.l2, 1e-12));
    CHECK_TRUE(approx(out.max_abs, 4.0, 1e-12));
    for (int i = 0; i < 8; ++i) CHECK_TRUE(out.first8[i] == data[static_cast<size_t>(i)]);
    t4x2_layer_tap_result_t bad_out{};
    CHECK_TRUE(t4x2_layer_tap_eval_cb(nullptr, 9, bad.data(), bad.size(), &bad_out) != 0);
    CHECK_EQ_INT(bad_out.ok, 0);
    CHECK_EQ_INT(bad_out.nan_count, 1);
    CHECK_TRUE(contains(bad_out.error, "non-finite") || contains(bad_out.error, "NaN"));

    // LayerTap registered callback round-trip.
    CbCtx ctx;
    tap.set_eval_callback(test_eval_cb, &ctx);
    t4x2_layer_tap_result_t out2{};
    CHECK_TRUE(tap.invoke_eval_callback(11, data.data(), data.size(), &out2));
    CHECK_EQ_INT(ctx.calls, 1);
    CHECK_EQ_INT(ctx.layer, 11);
    CHECK_EQ_INT(ctx.count, data.size());
    CHECK_EQ_INT(out2.layer, 11);
    CHECK_EQ_INT(out2.ok, 1);
    LayerTap no_cb;
    t4x2_layer_tap_result_t out3{};
    CHECK_TRUE(!no_cb.invoke_eval_callback(1, data.data(), data.size(), &out3));
    CHECK_TRUE(contains(out3.error, "callback"));
  }
}

struct MockMemSource : TeardownMemorySource {
  GpuMemorySnapshot snap;
  int calls = 0;
  std::function<void()> on_query;
  GpuMemorySnapshot query() override {
    ++calls;
    if (on_query) on_query();
    return snap;
  }
};

static GpuMemorySnapshot snap_bytes(uint64_t used0, uint64_t used1, uint64_t oom = 0, int pids = 0) {
  GpuMemorySnapshot s;
  s.ok = true;
  const uint64_t total = 15360ull * 1024 * 1024;
  s.total_bytes[0] = total;
  s.total_bytes[1] = total;
  s.used_bytes[0] = used0;
  s.used_bytes[1] = used1;
  s.free_bytes[0] = total - used0;
  s.free_bytes[1] = total - used1;
  s.oom_kill = oom;
  s.engine_pids = pids;
  return s;
}

static void test_cuda_guard() {
  TempDir td("guard_cuda");
  std::filesystem::path jsonl = td.path / "obs.jsonl";
  TelemetryLogger logger(jsonl.string(), TelemetryMeta{"sha", "bin"});
  CHECK_TRUE(logger.open());

  // Success is silent and returns true.
  CHECK_TRUE(t4x2_cuda_check_and_log(0, "cudaFree", "ctx", &logger));
  CHECK_EQ_INT(read_lines(jsonl).size(), 0);

  // CUDA_CHECK macro logs forensics and propagates failure out of a bool function.
  auto failing_call = []() -> int { return 2; };
  auto run = [&]() -> bool {
    CUDA_CHECK(&logger, failing_call(), "cudaMalloc", "scratch alloc");
    return true;
  };
  CHECK_TRUE(!run());
  auto lines = read_lines(jsonl);
  CHECK_EQ_INT(lines.size(), 1);
  CHECK_TRUE(valid_json(lines[0]));
  CHECK_TRUE(contains(lines[0], "\"event\":\"error\""));
  CHECK_TRUE(contains(lines[0], "\"code\":2"));
  CHECK_TRUE(contains(lines[0], "cudaErrorMemoryAllocation"));
  CHECK_TRUE(contains(lines[0], "\"op\":\"cudaMalloc\""));
  CHECK_TRUE(contains(lines[0], "\"context\":\"scratch alloc\""));
  CHECK_TRUE(contains(lines[0], "\"string\":"));
  CHECK_TRUE(contains(lines[0], "\"name\":"));

  // Error table covers unknown codes without crashing.
  CudaErrorInfo info = cuda_error_info(2, "cudaMalloc", "ctx");
  CHECK_EQ_INT(info.code, 2);
  CHECK_TRUE(info.name == "cudaErrorMemoryAllocation");
  CHECK_TRUE(!info.string.empty());
  CHECK_TRUE(info.op == "cudaMalloc" && info.context == "ctx");
  CudaErrorInfo unknown = cuda_error_info(424242, "op", "ctx");
  CHECK_TRUE(contains(unknown.name, "Unknown") || contains(unknown.name, "unknown"));
  CHECK_TRUE(!unknown.string.empty());
  CudaErrorInfo okinfo = cuda_error_info(0, "op", "ctx");
  CHECK_TRUE(okinfo.code == 0);
  CHECK_TRUE(!t4x2_cuda_check_and_log(1, "cudaDeviceSynchronize", "teardown", &logger));
  CHECK_EQ_INT(read_lines(jsonl).size(), 2);
}

static void test_teardown_guard() {
  TempDir td("teardown");
  std::filesystem::path jsonl = td.path / "obs.jsonl";
  TelemetryLogger logger(jsonl.string(), TelemetryMeta{"sha", "bin"});
  CHECK_TRUE(logger.open());
  {
    auto src = std::make_unique<MockMemSource>();
    MockMemSource* raw = src.get();
    raw->snap = snap_bytes(0, 0);
    bool cleaned = false;
    bool clean_before_query = false;
    raw->on_query = [&]() { clean_before_query = cleaned; };
    TeardownGuard guard(&logger, std::move(src));
    guard.register_cleanup([&]() { cleaned = true; }, "destroy_graphs_and_caches");
    TeardownResult r = guard.teardown("unit_test");
    CHECK_TRUE(r.ok);
    CHECK_TRUE(r.within_hard_bar);
    CHECK_TRUE(r.at_target);
    CHECK_TRUE(r.oom_kill_zero);
    CHECK_TRUE(r.engine_pids_zero);
    CHECK_EQ_INT(r.leaked_mib[0], 0);
    CHECK_EQ_INT(r.leaked_mib[1], 0);
    CHECK_TRUE(clean_before_query);
    CHECK_EQ_INT(raw->calls, 1);
    CHECK_TRUE(guard.teardown_done());
    CHECK_TRUE(std::find(r.actions.begin(), r.actions.end(), "destroy_graphs_and_caches") != r.actions.end());
    // Idempotent second call neither re-runs cleanup nor re-queries.
    TeardownResult r_again = guard.teardown("second");
    CHECK_EQ_INT(raw->calls, 1);
    CHECK_EQ_INT(r_again.leaked_mib[0], 0);
    auto lines = read_lines(jsonl);
    CHECK_EQ_INT(lines.size(), 1);
    CHECK_TRUE(valid_json(lines[0]));
    CHECK_TRUE(contains(lines[0], "\"event\":\"error\""));
    CHECK_TRUE(contains(lines[0], "\"op\":\"teardown\""));
    CHECK_TRUE(contains(lines[0], "\"reason\":\"unit_test\""));
    CHECK_TRUE(contains(lines[0], "\"at_target\":true"));
    CHECK_TRUE(contains(lines[0], "\"within_hard_bar\":true"));
    CHECK_TRUE(contains(lines[0], "\"leaked_mib\":[0,0]"));
  }
  // 128 MiB/GPU is inside the <=256 MiB free space hard bar but not 0/0 target.
  {
    auto src = std::make_unique<MockMemSource>();
    src->snap = snap_bytes(128ull * 1024 * 1024, 128ull * 1024 * 1024);
    TeardownGuard guard(&logger, std::move(src));
    TeardownResult r = guard.teardown("dirty_target");
    CHECK_TRUE(r.ok);
    CHECK_TRUE(r.within_hard_bar);
    CHECK_TRUE(!r.at_target);
    CHECK_EQ_INT(r.leaked_mib[0], 128);
    CHECK_EQ_INT(r.leaked_mib[1], 128);
  }
  // Exactly 256 MiB/GPU still within the hard bar; 257 MiB breaches.
  {
    auto src = std::make_unique<MockMemSource>();
    src->snap = snap_bytes(256ull * 1024 * 1024, 256ull * 1024 * 1024);
    TeardownGuard guard(&logger, std::move(src));
    TeardownResult r = guard.teardown("edge_256");
    CHECK_TRUE(r.ok);
    CHECK_TRUE(r.within_hard_bar);
    CHECK_EQ_INT(r.leaked_mib[0], 256);
  }
  {
    auto src = std::make_unique<MockMemSource>();
    src->snap = snap_bytes(257ull * 1024 * 1024, 0);
    TeardownGuard guard(&logger, std::move(src));
    TeardownResult r = guard.teardown("breach_257");
    CHECK_TRUE(!r.ok);
    CHECK_TRUE(!r.within_hard_bar);
    CHECK_TRUE(contains(r.error, "256"));
    CHECK_EQ_INT(r.leaked_mib[0], 257);
  }
  // OOM kill or lingering engine PIDs fail teardown.
  {
    auto src = std::make_unique<MockMemSource>();
    src->snap = snap_bytes(0, 0, 1, 0);
    TeardownGuard guard(&logger, std::move(src));
    TeardownResult r = guard.teardown("oom");
    CHECK_TRUE(!r.ok);
    CHECK_TRUE(!r.oom_kill_zero);
    CHECK_TRUE(contains(r.error, "oom"));
  }
  {
    auto src = std::make_unique<MockMemSource>();
    src->snap = snap_bytes(0, 0, 0, 2);
    TeardownGuard guard(&logger, std::move(src));
    TeardownResult r = guard.teardown("pids");
    CHECK_TRUE(!r.ok);
    CHECK_TRUE(!r.engine_pids_zero);
    CHECK_EQ_INT(r.engine_pids, 2);
    CHECK_TRUE(contains(r.error, "pid") || contains(r.error, "PID"));
  }
  // Destructor runs teardown if user forgot, emitting clean JSONL.
  {
    size_t before = read_lines(jsonl).size();
    auto src = std::make_unique<MockMemSource>();
    src->snap = snap_bytes(0, 0);
    {
      TeardownGuard guard(&logger, std::move(src));
      guard.register_cleanup([]() {}, "noop");
    }
    auto lines = read_lines(jsonl);
    CHECK_EQ_INT(lines.size(), before + 1);
    CHECK_TRUE(contains(lines.back(), "\"reason\":\"destructor\""));
  }
  // Source failure fails loud.
  {
    auto src = std::make_unique<MockMemSource>();
    src->snap = snap_bytes(0, 0);
    src->snap.ok = false;
    src->snap.error = "cudaMemGetInfo failed";
    TeardownGuard guard(&logger, std::move(src));
    TeardownResult r = guard.teardown("query_fail");
    CHECK_TRUE(!r.ok);
    CHECK_TRUE(contains(r.error, "cudaMemGetInfo failed"));
  }
}

static void test_teardown_signals_and_atexit() {
  // SIGTERM: child process raises SIGTERM, handler tears down, emits JSONL, exits 143.
  for (int sig : {SIGTERM, SIGINT}) {
    TempDir td(sig == SIGTERM ? "sigterm" : "sigint");
    auto jsonl = td.path / "obs.jsonl";
    auto marker = td.path / "cleaned.marker";
    pid_t pid = fork();
    CHECK_TRUE(pid >= 0);
    if (pid == 0) {
      TelemetryLogger logger(jsonl.string(), TelemetryMeta{"sha", "bin"});
      if (!logger.open()) _exit(90);
      auto src = std::make_unique<MockMemSource>();
      src->snap = snap_bytes(0, 0);
      auto* guard = new TeardownGuard(&logger, std::move(src));
      guard->register_cleanup([&marker]() {
        std::ofstream f(marker, std::ios::binary | std::ios::trunc);
        f << "ok\n";
        f.flush();
      }, "cleanup_marker");
      guard->set_process_handlers(true);
      raise(sig);
      _exit(77);
    }
    int status = 0;
    CHECK_TRUE(waitpid(pid, &status, 0) == pid);
    CHECK_TRUE(WIFEXITED(status));
    CHECK_EQ_INT(WEXITSTATUS(status), 128 + sig);
    CHECK_TRUE(std::filesystem::exists(marker));
    auto lines = read_lines(jsonl);
    CHECK_TRUE(!lines.empty());
    if (!lines.empty()) {
      CHECK_TRUE(valid_json(lines.back()));
      CHECK_TRUE(contains(lines.back(), "\"event\":\"error\""));
      CHECK_TRUE(contains(lines.back(), "\"op\":\"teardown\""));
      CHECK_TRUE(contains(lines.back(), "\"reason\":\"signal:"));
      CHECK_TRUE(contains(lines.back(), sig == SIGTERM ? "SIGTERM" : "SIGINT"));
      CHECK_TRUE(contains(lines.back(), "\"within_hard_bar\":true"));
    }
  }
  // atexit: normal exit triggers teardown and JSONL emission.
  {
    TempDir td("atexit");
    auto jsonl = td.path / "obs.jsonl";
    auto marker = td.path / "cleaned.marker";
    pid_t pid = fork();
    CHECK_TRUE(pid >= 0);
    if (pid == 0) {
      // Heap-allocated so logger/guard stay alive when atexit handlers run.
      auto* logger = new TelemetryLogger(jsonl.string(), TelemetryMeta{"sha", "bin"});
      if (!logger->open()) _exit(91);
      auto src = std::make_unique<MockMemSource>();
      src->snap = snap_bytes(0, 0);
      auto* guard = new TeardownGuard(logger, std::move(src));
      guard->register_cleanup([&marker]() {
        std::ofstream f(marker, std::ios::binary | std::ios::trunc);
        f << "ok\n";
        f.flush();
      }, "cleanup_marker");
      guard->set_process_handlers(true);
      std::exit(0);
    }
    int status = 0;
    CHECK_TRUE(waitpid(pid, &status, 0) == pid);
    CHECK_TRUE(WIFEXITED(status));
    CHECK_EQ_INT(WEXITSTATUS(status), 0);
    CHECK_TRUE(std::filesystem::exists(marker));
    auto lines = read_lines(jsonl);
    CHECK_TRUE(!lines.empty());
    if (!lines.empty()) {
      CHECK_TRUE(valid_json(lines.back()));
      CHECK_TRUE(contains(lines.back(), "\"event\":\"error\""));
      CHECK_TRUE(contains(lines.back(), "\"op\":\"teardown\""));
      CHECK_TRUE(contains(lines.back(), "\"reason\":\"atexit\""));
      CHECK_TRUE(contains(lines.back(), "\"ok\":true"));
    }
  }
}

static void test_obs_producers_and_live_counters() {
  // /proc/<pid>/io rchar parsing: read_bytes is 0 on fuse.gcsfuse, rchar is
  // the counter that must be captured explicitly.
  {
    ProcIoSnapshot snap;
    const std::string text =
        "rchar: 1234567\n"
        "wchar: 890\n"
        "syscr: 42\n"
        "syscw: 7\n"
        "read_bytes: 0\n"
        "write_bytes: 4096\n"
        "cancelled_write_bytes: 0\n";
    CHECK_TRUE(parse_proc_io_text(text, &snap));
    CHECK_TRUE(snap.ok && snap.rchar_found);
    CHECK_EQ_INT(snap.rchar, 1234567);
    CHECK_EQ_INT(snap.read_bytes, 0);
    CHECK_EQ_INT(snap.wchar, 890);
    std::string js = proc_io_to_json(snap).dump();
    CHECK_TRUE(contains(js, "\"rchar\":1234567"));
    CHECK_TRUE(contains(js, "\"read_bytes\":0"));
  }
  {
    ProcIoSnapshot snap;
    CHECK_TRUE(read_proc_io_self(&snap));
    CHECK_TRUE(snap.rchar_found);
  }
  // GGUF post-boot read tracking via rchar deltas.
  {
    GgufReadTracker tr;
    CHECK_TRUE(!tr.gguf_fd_closed);
    CHECK_EQ_INT(tr.post_boot_read_bytes(5000), 0);
    tr.mark_fd_closed(1000);
    CHECK_TRUE(tr.gguf_fd_closed);
    CHECK_EQ_INT(tr.post_boot_read_bytes(1000), 0);
    CHECK_EQ_INT(tr.post_boot_read_bytes(1500), 500);
    std::string js = tr.to_json(1500).dump();
    CHECK_TRUE(contains(js, "\"gguf_fd_closed\":true"));
    CHECK_TRUE(contains(js, "\"gguf_post_boot_read_bytes\":500"));
  }
  // Strict JSON parser: nested values, escapes, literals; trailing/bad input fails.
  {
    JsonValue root;
    std::string err;
    CHECK_TRUE(parse_json(
        "{\"a\":[1,2.5,true,null,\"x\\n\\u0041\"],\"b\":{\"c\":-3e2}}", &root, &err));
    uint64_t u = 0;
    CHECK_TRUE(!root.get_u64("a", &u));  // array is not a u64
    double d = 0.0;
    CHECK_TRUE(root.get_double("b", &d) == false);  // b is an object
    const JsonValue* b = root.find("b");
    CHECK_TRUE(b != nullptr && b->get_double("c", &d) && approx(d, -300.0));
    const JsonValue* a = root.find("a");
    CHECK_TRUE(a != nullptr && a->array_value.size() == 5);
    CHECK_TRUE(a != nullptr && a->array_value[4].string_value == std::string("x\nA"));
    CHECK_TRUE(!parse_json("{\"a\":1} trailing", &root, &err));
    CHECK_TRUE(!parse_json("{\"a\":}", &root, &err));
    CHECK_TRUE(!parse_json("{\"a\":\"\\q\"}", &root, &err));
    CHECK_TRUE(!parse_json("[1,]", &root, &err));
  }
  // cgroup memory.stat parsing (anon/file/memory.peak).
  {
    CgroupInfo info;
    CHECK_TRUE(parse_memory_stat_text(
        "anon 1048576\nfile 2097152\nmemory.peak 4194304\nkernel 1024\n", &info));
    CHECK_TRUE(info.has_memory_stat && info.has_stat_anon && info.has_stat_file);
    CHECK_EQ_INT(info.stat_anon_bytes, 1048576);
    CHECK_EQ_INT(info.stat_file_bytes, 2097152);
    CHECK_TRUE(info.has_stat_memory_peak);
    CHECK_EQ_INT(info.stat_memory_peak_bytes, 4194304);
    CgroupInfo bad;
    std::string err;
    CHECK_TRUE(!parse_memory_stat_text("anon notanumber\n", &bad, &err));
    CHECK_TRUE(!err.empty());
  }
  // Preflight directory parse picks up memory.stat beside memory.events.
  {
    TempDir td("memstat");
    auto cg = td.path / "cgroup";
    auto pr = td.path / "proc";
    write_file(cg / "memory.max", "max\n");
    write_file(cg / "memory.current", "1048576\n");
    write_file(cg / "memory.peak", "8388608\n");
    write_file(cg / "memory.events", "oom 0\nmax 0\noom_kill 0\n");
    write_file(cg / "memory.stat", "anon 1048576\nfile 2097152\n");
    write_file(pr / "self" / "status", "Name:\tt\nVmHWM:\t 1024 kB\n");
    write_file(pr / "meminfo", "Cached: 2048 kB\n");
    CgroupInfo info;
    std::string err;
    CHECK_TRUE(PreflightProbe::parse_cgroup_dir(cg.string(), pr.string(), 0, &info, &err));
    CHECK_TRUE(info.has_memory_stat);
    CHECK_EQ_INT(info.stat_anon_bytes, 1048576);
    CHECK_EQ_INT(info.stat_file_bytes, 2097152);
    CHECK_EQ_INT(info.oom_kill, 0);
  }
  // Unwired counters: fail-closed nulls + counters_wired:false.
  {
    WaterfallTracker w;
    std::string js = w.cache_json(StepPhase::TG).dump();
    CHECK_TRUE(valid_json(js));
    CHECK_TRUE(contains(js, "\"counters_wired\":false"));
    CHECK_TRUE(contains(js, "\"sync_counter\":null"));
    CHECK_TRUE(contains(js, "\"exposed_h2d_ms\":null"));
    CHECK_TRUE(contains(js, "\"sched_copy_misses\":null"));
    CHECK_TRUE(contains(js, "\"gguf_fd_closed\":null"));
    CHECK_TRUE(contains(js, "\"gguf_post_boot_read_bytes\":null"));
    CHECK_TRUE(!w.apply_t4x2_obs_moe("T4X2_OBS_MOE {not json"));
    CHECK_TRUE(!w.cache(StepPhase::TG).counters_wired);
  }
  // Wired counters from a live T4X2_OBS_MOE contract line.
  {
    WaterfallTracker w;
    const std::string line =
        "T4X2_OBS_MOE {\"tg_hits\":10,\"tg_misses\":5,\"tg_miss_bytes\":5000,"
        "\"pp_hits\":20,\"pp_misses\":4,\"pp_miss_bytes\":4000,"
        "\"sched_copy_misses\":3,\"sched_copy_miss_bytes\":3000,\"cpu_experts\":2,"
        "\"exposed_h2d_ms\":12.5,\"sync_counter\":7,\"graph_recapture_count\":2,"
        "\"spilled_expert_cpu_fallback_count\":1,\"hot_eviction_on_miss_count\":4,"
        "\"gguf_fd_closed\":false,\"gguf_post_boot_read_bytes\":0}";
    CHECK_TRUE(w.apply_t4x2_obs_moe(line));
    const CachePhaseStats& tg = w.cache(StepPhase::TG);
    CHECK_TRUE(tg.counters_wired);
    CHECK_EQ_INT(tg.expert_hit_count, 10);
    CHECK_EQ_INT(tg.expert_access_count, 15);
    CHECK_EQ_INT(tg.h2d_miss_bytes, 5000);
    CHECK_EQ_INT(tg.sync_counter, 7);
    CHECK_EQ_INT(tg.graph_recapture_count, 2);
    CHECK_EQ_INT(tg.spilled_expert_cpu_fallback_count, 1);
    CHECK_EQ_INT(tg.hot_eviction_on_miss_count, 4);
    CHECK_TRUE(tg.has_exposed_h2d_ms && approx(tg.exposed_h2d_ms, 12.5));
    CHECK_EQ_INT(tg.sched_copy_misses, 3);
    CHECK_EQ_INT(tg.sched_copy_miss_bytes, 3000);
    CHECK_TRUE(tg.has_gguf_fd_closed && !tg.gguf_fd_closed);
    CHECK_TRUE(tg.has_gguf_post_boot_read_bytes);
    CHECK_EQ_INT(tg.gguf_post_boot_read_bytes, 0);
    const CachePhaseStats& pp = w.cache(StepPhase::PP);
    CHECK_EQ_INT(pp.expert_hit_count, 20);
    CHECK_EQ_INT(pp.expert_access_count, 24);
    CHECK_EQ_INT(pp.h2d_miss_bytes, 4000);
    std::string js = w.to_step_profile_json(StepPhase::TG).dump();
    CHECK_TRUE(valid_json(js));
    CHECK_TRUE(contains(js, "\"counters_wired\":true"));
    CHECK_TRUE(contains(js, "\"sync_counter\":7"));
    CHECK_TRUE(contains(js, "\"graph_recapture_count\":2"));
    CHECK_TRUE(contains(js, "\"spilled_expert_cpu_fallback_count\":1"));
    CHECK_TRUE(contains(js, "\"hot_eviction_on_miss_count\":4"));
    CHECK_TRUE(contains(js, "\"exposed_h2d_ms\":12.5"));
    CHECK_TRUE(contains(js, "\"sched_copy_misses\":3"));
    CHECK_TRUE(contains(js, "\"gguf_fd_closed\":false"));
    CHECK_TRUE(contains(js, "\"gguf_post_boot_read_bytes\":0"));
  }
  // Full (guard_mib=13887) and Cap20 (guard_mib=9600) TP MoE cache emit_obs JSON contract,
  // including zero-miss exposed_h2d_ms=0.0 edge case.
  {
    const std::string full_line =
        "T4X2_OBS_MOE {\"gguf_fd_closed\":true,\"gguf_post_boot_read_bytes\":0,"
        "\"pinned_mib\":256.00,\"cold_pool_mib\":6407.00,\"hot_bank_mib\":11061.00,"
        "\"guard_mib\":13887,\"ledger_mib\":[13887.00,13887.00],"
        "\"hot_slots_per_layer\":276,\"n_moe_layers\":40,"
        "\"sync_counter\":4,\"meta_split1_syncs\":0,\"graph_recapture_count\":1,"
        "\"spilled_expert_cpu_fallback_count\":0,\"hot_eviction_on_miss_count\":0,"
        "\"exposed_h2d_ms\":3.450,\"host_call_us_per_layer\":1.924,\"host_call_overhead_pct\":1.250,"
        "\"hits\":150078,\"misses\":50262,\"h2d_miss_bytes\":51110608896,"
        "\"tg_hits\":150078,\"tg_misses\":50262,\"tg_miss_bytes\":51110608896,"
        "\"counters_wired\":true}";
    WaterfallTracker w_full;
    CHECK_TRUE(w_full.apply_t4x2_obs_moe(full_line));
    const CachePhaseStats& tg_full = w_full.cache(StepPhase::TG);
    CHECK_TRUE(tg_full.counters_wired);
    CHECK_EQ_INT(tg_full.sync_counter, 4);
    CHECK_EQ_INT(tg_full.graph_recapture_count, 1);
    CHECK_EQ_INT(tg_full.spilled_expert_cpu_fallback_count, 0);
    CHECK_EQ_INT(tg_full.hot_eviction_on_miss_count, 0);
    CHECK_TRUE(tg_full.has_exposed_h2d_ms && approx(tg_full.exposed_h2d_ms, 3.450));
    CHECK_TRUE(tg_full.has_gguf_fd_closed && tg_full.gguf_fd_closed);
    CHECK_EQ_INT(tg_full.gguf_post_boot_read_bytes, 0);
    CHECK_EQ_INT(tg_full.expert_hit_count, 150078);
    CHECK_EQ_INT(tg_full.expert_access_count, 150078 + 50262);
    CHECK_EQ_INT(tg_full.h2d_miss_bytes, 51110608896ULL);

    const std::string cap20_zero_miss_line =
        "T4X2_OBS_MOE {\"gguf_fd_closed\":true,\"gguf_post_boot_read_bytes\":0,"
        "\"pinned_mib\":256.00,\"cold_pool_mib\":14981.00,\"hot_bank_mib\":6774.00,"
        "\"guard_mib\":9600,\"ledger_mib\":[9600.00,9600.00],"
        "\"hot_slots_per_layer\":146,\"n_moe_layers\":40,"
        "\"sync_counter\":2,\"meta_split1_syncs\":0,\"graph_recapture_count\":0,"
        "\"spilled_expert_cpu_fallback_count\":0,\"hot_eviction_on_miss_count\":0,"
        "\"exposed_h2d_ms\":0.000,\"host_call_us_per_layer\":0.000,\"host_call_overhead_pct\":0.000,"
        "\"hits\":4096,\"misses\":0,\"h2d_miss_bytes\":0,"
        "\"tg_hits\":4096,\"tg_misses\":0,\"tg_miss_bytes\":0,"
        "\"counters_wired\":true}";
    WaterfallTracker w_cap;
    CHECK_TRUE(w_cap.apply_t4x2_obs_moe(cap20_zero_miss_line));
    const CachePhaseStats& tg_cap = w_cap.cache(StepPhase::TG);
    CHECK_TRUE(tg_cap.counters_wired);
    CHECK_EQ_INT(tg_cap.sync_counter, 2);
    CHECK_EQ_INT(tg_cap.graph_recapture_count, 0);
    CHECK_TRUE(tg_cap.has_exposed_h2d_ms && approx(tg_cap.exposed_h2d_ms, 0.0));
  }
  // Concurrent atomic increments mirroring t4x2_tp_moe_cache::record_sync() / record_graph_recapture().
  {
    struct AtomicCounterHarness {
      std::atomic<uint64_t> sync_counter{0};
      std::atomic<uint64_t> graph_recapture_count{0};
      void record_sync() { sync_counter.fetch_add(1, std::memory_order_relaxed); }
      void record_graph_recapture() { graph_recapture_count.fetch_add(1, std::memory_order_relaxed); }
    } harness;
    constexpr int kThreads = 8;
    constexpr int kIters = 10000;
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
      threads.emplace_back([&]() {
        for (int i = 0; i < kIters; ++i) {
          harness.record_sync();
          if ((i & 3) == 0) harness.record_graph_recapture();
        }
      });
    }
    for (auto& th : threads) th.join();
    CHECK_EQ_INT(harness.sync_counter.load(std::memory_order_relaxed), kThreads * kIters);
    CHECK_EQ_INT(harness.graph_recapture_count.load(std::memory_order_relaxed), kThreads * (kIters / 4));
  }
}

int main() {
  test_cli();
  test_telemetry();
  test_preflight();
  test_waterfall();
  test_layer_tap();
  test_cuda_guard();
  test_teardown_guard();
  test_teardown_signals_and_atexit();
  test_obs_producers_and_live_counters();
  std::printf("obs_tests: %d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
