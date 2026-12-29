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
