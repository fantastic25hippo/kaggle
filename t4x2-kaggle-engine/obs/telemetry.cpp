#include "telemetry.hpp"

#include <cmath>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <sstream>

namespace t4x2 {

namespace {
std::string to_lower(std::string s) {
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return s;
}

bool looks_like_secret_value(const std::string& v) {
  static const char* kPrefixes[] = {"KGAT_", "ghp_", "gho_", "github_pat_", "sk-", "AIza", "xoxb-"};
  for (const char* p : kPrefixes) {
    if (v.rfind(p, 0) == 0) return true;
  }
  // Token embedded in a longer value (e.g. "token ghp_...").
  for (const char* p : {"KGAT_", "ghp_", "github_pat_", "xoxb-", "sk-"}) {
    if (v.find(p) != std::string::npos) return true;
  }
  return false;
}
}  // namespace

bool JsonObject::is_secret_key(const std::string& key) {
  std::string k = to_lower(key);
  static const char* kBanned[] = {"secret", "token", "password", "passwd", "api_key",
                                  "apikey", "kaggle_key", "private_key", "authorization",
                                  "credential", "access_key"};
  for (const char* b : kBanned) {
    if (k.find(b) != std::string::npos) return true;
  }
  return false;
}

std::string JsonObject::escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  return out;
}

std::string JsonObject::escape_value(const std::string& s) {
  if (looks_like_secret_value(s)) return "<redacted>";
  return s;
}

std::string JsonObject::format_double(double value) {
  if (!std::isfinite(value)) return "null";
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.12g", value);
  return buf;
}

void JsonObject::put(const std::string& key, std::string json_value) {
  if (is_secret_key(key)) return;
  for (auto& kv : fields_) {
    if (kv.first == key) {
      kv.second = std::move(json_value);
      return;
    }
  }
  fields_.emplace_back(key, std::move(json_value));
}

JsonObject& JsonObject::str(const std::string& key, const std::string& value) {
  put(key, "\"" + escape(escape_value(value)) + "\"");
  return *this;
}

JsonObject& JsonObject::i64(const std::string& key, int64_t value) {
  put(key, std::to_string(value));
  return *this;
}

JsonObject& JsonObject::u64(const std::string& key, uint64_t value) {
  put(key, std::to_string(value));
  return *this;
}

JsonObject& JsonObject::i32(const std::string& key, int value) {
  put(key, std::to_string(value));
  return *this;
}

JsonObject& JsonObject::dbl(const std::string& key, double value) {
  put(key, format_double(value));
  return *this;
}

JsonObject& JsonObject::boolean(const std::string& key, bool value) {
  put(key, value ? "true" : "false");
  return *this;
}

JsonObject& JsonObject::raw(const std::string& key, const std::string& raw_json) {
  put(key, raw_json);
  return *this;
}

JsonObject& JsonObject::null(const std::string& key) {
  put(key, "null");
  return *this;
}

JsonObject& JsonObject::str_array(const std::string& key, const std::vector<std::string>& values) {
  std::string out = "[";
  for (size_t i = 0; i < values.size(); ++i) {
    if (i) out += ",";
    out += "\"" + escape(escape_value(values[i])) + "\"";
  }
  out += "]";
  put(key, out);
  return *this;
}

JsonObject& JsonObject::dbl_array(const std::string& key, const std::vector<double>& values) {
  std::string out = "[";
  for (size_t i = 0; i < values.size(); ++i) {
    if (i) out += ",";
    out += format_double(values[i]);
  }
  out += "]";
  put(key, out);
  return *this;
}

JsonObject& JsonObject::u64_array(const std::string& key, const std::vector<uint64_t>& values) {
  std::string out = "[";
  for (size_t i = 0; i < values.size(); ++i) {
    if (i) out += ",";
    out += std::to_string(values[i]);
  }
  out += "]";
  put(key, out);
  return *this;
}

JsonObject& JsonObject::bool_array(const std::string& key, const std::vector<bool>& values) {
  std::string out = "[";
  for (size_t i = 0; i < values.size(); ++i) {
    if (i) out += ",";
    out += values[i] ? "true" : "false";
  }
  out += "]";
  put(key, out);
  return *this;
}

JsonObject& JsonObject::bool_matrix(const std::string& key, const bool m[2][2]) {
  std::string out = "[[";
  out += m[0][0] ? "true" : "false";
  out += ",";
  out += m[0][1] ? "true" : "false";
  out += "],[";
  out += m[1][0] ? "true" : "false";
  out += ",";
  out += m[1][1] ? "true" : "false";
  out += "]]";
  put(key, out);
  return *this;
}

std::string JsonObject::dump_members() const {
  std::string out;
  for (size_t i = 0; i < fields_.size(); ++i) {
    if (i) out += ",";
    out += "\"" + escape(fields_[i].first) + "\":" + fields_[i].second;
  }
  return out;
}

std::string JsonObject::dump() const { return "{" + dump_members() + "}"; }

TelemetryLogger::TelemetryLogger(std::string jsonl_path, TelemetryMeta meta)
    : path_(std::move(jsonl_path)), meta_(std::move(meta)) {}

TelemetryLogger::~TelemetryLogger() { close(); }

bool TelemetryLogger::open(std::string* err) {
  std::lock_guard<std::mutex> lk(mu_);
  return ensure_open_locked(err);
}

bool TelemetryLogger::ensure_open_locked(std::string* err) {
  if (opened_) return true;
  if (path_.empty()) {
    last_error_ = "telemetry jsonl path is empty";
    if (err) *err = last_error_;
    return false;
  }
  // Only open existing/creatable paths; do not silently mkdir parents.
  auto* f = new std::ofstream(path_, std::ios::out | std::ios::app);
  if (!f->is_open()) {
    last_error_ = "failed to open telemetry jsonl: " + path_;
    delete f;
    if (err) *err = last_error_;
    return false;
  }
  stream_ = f;
  opened_ = true;
  last_error_.clear();
  if (err) err->clear();
  return true;
}

void TelemetryLogger::close() {
  std::lock_guard<std::mutex> lk(mu_);
  if (stream_) {
    auto* f = static_cast<std::ofstream*>(stream_);
    f->flush();
    f->close();
    delete f;
    stream_ = nullptr;
  }
  opened_ = false;
}

bool TelemetryLogger::is_open() const {
  std::lock_guard<std::mutex> lk(mu_);
  return opened_;
}

uint64_t TelemetryLogger::records() const {
  std::lock_guard<std::mutex> lk(mu_);
  return records_;
}

uint64_t TelemetryLogger::last_ts_ns() const {
  std::lock_guard<std::mutex> lk(mu_);
  return last_ts_ns_;
}

uint64_t TelemetryLogger::now_ns() {
  struct timespec ts {};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull + static_cast<uint64_t>(ts.tv_nsec);
}

bool TelemetryLogger::write_record_locked(const std::string& event, const JsonObject& body) {
  std::string err;
  if (!ensure_open_locked(&err)) return false;
  uint64_t ts = now_ns();
  if (ts <= last_ts_ns_) ts = last_ts_ns_ + 1;
  last_ts_ns_ = ts;
  std::string line = "{\"ts_ns\":" + std::to_string(ts) + ",\"event\":\"" +
                     JsonObject::escape(event) + "\",\"git_sha\":\"" +
                     JsonObject::escape(meta_.git_sha) + "\",\"binary_sha256\":\"" +
                     JsonObject::escape(meta_.binary_sha256) + "\"";
  std::string members = body.dump_members();
  if (!members.empty()) line += "," + members;
  line += "}\n";
  auto* f = static_cast<std::ofstream*>(stream_);
  f->write(line.data(), static_cast<std::streamsize>(line.size()));
  f->flush();
  if (!*f) {
    last_error_ = "failed writing telemetry jsonl: " + path_;
    return false;
  }
  ++records_;
  last_error_.clear();
  return true;
}

bool TelemetryLogger::log(const std::string& event, const JsonObject& body) {
  std::lock_guard<std::mutex> lk(mu_);
  return write_record_locked(event, body);
}

bool TelemetryLogger::log_boot(const JsonObject& body) { return log("boot", body); }
bool TelemetryLogger::log_memory_plan(const JsonObject& body) { return log("memory_plan", body); }
bool TelemetryLogger::log_step_profile(const JsonObject& body) {
  return log("step_profile", body);
}
bool TelemetryLogger::log_parity_check(const JsonObject& body) {
  return log("parity_check", body);
}
bool TelemetryLogger::log_error(const JsonObject& body) { return log("error", body); }

}  // namespace t4x2
