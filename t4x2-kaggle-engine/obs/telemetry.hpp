#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace t4x2 {

// Minimal dependency-free JSON object serializer with deterministic key order.
// Keys that look like secrets are dropped and token-like values are redacted.
class JsonObject {
 public:
  JsonObject& str(const std::string& key, const std::string& value);
  JsonObject& i64(const std::string& key, int64_t value);
  JsonObject& u64(const std::string& key, uint64_t value);
  JsonObject& i32(const std::string& key, int value);
  JsonObject& dbl(const std::string& key, double value);
  JsonObject& boolean(const std::string& key, bool value);
  JsonObject& raw(const std::string& key, const std::string& raw_json);
  JsonObject& null(const std::string& key);
  JsonObject& str_array(const std::string& key, const std::vector<std::string>& values);
  JsonObject& dbl_array(const std::string& key, const std::vector<double>& values);
  JsonObject& u64_array(const std::string& key, const std::vector<uint64_t>& values);
  JsonObject& bool_array(const std::string& key, const std::vector<bool>& values);
  JsonObject& bool_matrix(const std::string& key, const bool m[2][2]);

  // Serialized object including braces, and members without outer braces.
  std::string dump() const;
  std::string dump_members() const;
  bool empty() const { return fields_.empty(); }
  const std::vector<std::pair<std::string, std::string>>& fields() const { return fields_; }

  static std::string escape(const std::string& s);
  static std::string escape_value(const std::string& s);
  static std::string format_double(double value);
  static bool is_secret_key(const std::string& key);

 private:
  void put(const std::string& key, std::string json_value);
  std::vector<std::pair<std::string, std::string>> fields_;
};

struct TelemetryMeta {
  std::string git_sha;
  std::string binary_sha256;
};

// Strict minimal recursive-descent JSON parser (objects, arrays, strings with
// escapes, numbers, booleans, nulls). Used for oracle files and T4X2_OBS_MOE
// lines; replaces substring extraction hacks in the launcher.
struct JsonValue {
  enum class Type { Null, Bool, Number, String, Array, Object };
  Type type = Type::Null;
  bool bool_value = false;
  double number_value = 0.0;
  std::string string_value;
  std::vector<JsonValue> array_value;
  std::vector<std::pair<std::string, JsonValue>> object_value;

  const JsonValue* find(const std::string& key) const;
  bool get_u64(const std::string& key, uint64_t* out) const;
  bool get_i64(const std::string& key, int64_t* out) const;
  bool get_double(const std::string& key, double* out) const;
  bool get_bool(const std::string& key, bool* out) const;
  bool get_string(const std::string& key, std::string* out) const;
};

// Parses exactly one JSON value at `pos` (after optional whitespace) and sets
// *consumed to the offset just past the value. Trailing content is allowed;
// use parse_json for whole-text strictness.
bool parse_json_prefix(const std::string& text, size_t pos, JsonValue* out,
                       size_t* consumed, std::string* err);
// Parses `text` as a single JSON value with only whitespace allowed after it.
bool parse_json(const std::string& text, JsonValue* out, std::string* err = nullptr);

// /proc/<pid>/io snapshot. `rchar` is captured explicitly: on fuse.gcsfuse
// `read_bytes` stays 0, so post-boot GGUF reads must be measured via rchar.
struct ProcIoSnapshot {
  uint64_t rchar = 0;
  uint64_t wchar = 0;
  uint64_t syscr = 0;
  uint64_t syscw = 0;
  uint64_t read_bytes = 0;
  uint64_t write_bytes = 0;
  uint64_t cancelled_write_bytes = 0;
  bool rchar_found = false;
  bool ok = false;
};

// Reads an entire file in binary mode into *out. Returns false without mutating
// *out if the file cannot be opened.
bool read_text_file(const std::string& path, std::string* out);

bool parse_proc_io_text(const std::string& text, ProcIoSnapshot* out);
bool read_proc_io_for_pid(int pid, ProcIoSnapshot* out, std::string* err = nullptr);
bool read_proc_io_self(ProcIoSnapshot* out, std::string* err = nullptr);
JsonObject proc_io_to_json(const ProcIoSnapshot& snap);

// Tracks GGUF reads after boot: baseline rchar is taken when the fd is
// marked closed; any later rchar growth is post-boot read traffic.
struct GgufReadTracker {
  uint64_t baseline_rchar = 0;
  bool baseline_set = false;
  bool gguf_fd_closed = false;

  void mark_fd_closed(uint64_t current_rchar);
  uint64_t post_boot_read_bytes(uint64_t current_rchar) const;
  JsonObject to_json(uint64_t current_rchar) const;
};

// Structured JSONL telemetry writer. Every record carries monotonic ts_ns,
// event name, git_sha and binary_sha256.
class TelemetryLogger {
 public:
  TelemetryLogger(std::string jsonl_path, TelemetryMeta meta);
  ~TelemetryLogger();

  TelemetryLogger(const TelemetryLogger&) = delete;
  TelemetryLogger& operator=(const TelemetryLogger&) = delete;

  bool open(std::string* err = nullptr);
  void close();
  bool is_open() const;
  const std::string& path() const { return path_; }
  const std::string& last_error() const { return last_error_; }
  bool ok() const { return last_error_.empty(); }
  uint64_t records() const;
  uint64_t last_ts_ns() const;

  bool log(const std::string& event, const JsonObject& body);
  bool log_boot(const JsonObject& body);
  bool log_memory_plan(const JsonObject& body);
  bool log_step_profile(const JsonObject& body);
  bool log_parity_check(const JsonObject& body);
  bool log_error(const JsonObject& body);

  // CLOCK_MONOTONIC nanoseconds (not wall clock).
  static uint64_t now_ns();

 private:
  bool ensure_open_locked(std::string* err);
  bool write_record_locked(const std::string& event, const JsonObject& body);

  std::string path_;
  TelemetryMeta meta_;
  mutable std::mutex mu_;
  void* stream_ = nullptr;  // std::ofstream* kept out of the public header
  bool opened_ = false;
  std::string last_error_;
  uint64_t records_ = 0;
  uint64_t last_ts_ns_ = 0;
};

}  // namespace t4x2
