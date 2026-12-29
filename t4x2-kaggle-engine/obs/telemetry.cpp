#include "telemetry.hpp"

#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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

namespace {

void append_utf8(std::string* out, uint32_t cp) {
  if (cp < 0x80) {
    out->push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    out->push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    out->push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out->push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out->push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
}

struct JsonParser {
  const std::string& s;
  size_t i = 0;
  std::string* err = nullptr;
  int depth = 0;

  bool fail(const std::string& why) {
    if (err && err->empty()) *err = why + " at offset " + std::to_string(i);
    return false;
  }
  void ws() {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
  }
  bool parse_hex4(uint32_t* out) {
    if (i + 4 > s.size()) return fail("truncated \\u escape");
    uint32_t v = 0;
    for (int k = 0; k < 4; ++k) {
      char c = s[i++];
      v <<= 4;
      if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
      else return fail("bad hex digit in \\u escape");
    }
    *out = v;
    return true;
  }
  bool parse_string(std::string* out) {
    if (i >= s.size() || s[i] != '"') return fail("expected string");
    ++i;
    std::string v;
    while (i < s.size()) {
      unsigned char c = static_cast<unsigned char>(s[i++]);
      if (c == '"') { *out = v; return true; }
      if (c < 0x20) return fail("raw control character in string");
      if (c != '\\') { v.push_back(static_cast<char>(c)); continue; }
      if (i >= s.size()) return fail("dangling escape");
      char e = s[i++];
      switch (e) {
        case '"': v.push_back('"'); break;
        case '\\': v.push_back('\\'); break;
        case '/': v.push_back('/'); break;
        case 'b': v.push_back('\b'); break;
        case 'f': v.push_back('\f'); break;
        case 'n': v.push_back('\n'); break;
        case 'r': v.push_back('\r'); break;
        case 't': v.push_back('\t'); break;
        case 'u': {
          uint32_t cp = 0;
          if (!parse_hex4(&cp)) return false;
          if (cp >= 0xD800 && cp <= 0xDBFF) {
            if (i + 1 < s.size() && s[i] == '\\' && s[i + 1] == 'u') {
              i += 2;
              uint32_t lo = 0;
              if (!parse_hex4(&lo)) return false;
              if (lo < 0xDC00 || lo > 0xDFFF) return fail("bad surrogate pair");
              cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
            } else {
              return fail("unpaired high surrogate");
            }
          } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
            return fail("unpaired low surrogate");
          }
          append_utf8(&v, cp);
          break;
        }
        default: return fail("bad string escape");
      }
    }
    return fail("unterminated string");
  }
  bool parse_number(JsonValue* out) {
    size_t start = i;
    if (i < s.size() && s[i] == '-') ++i;
    if (i >= s.size()) return fail("bad number");
    if (s[i] == '0') {
      ++i;
    } else if (s[i] >= '1' && s[i] <= '9') {
      while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
    } else {
      return fail("bad number");
    }
    if (i < s.size() && s[i] == '.') {
      ++i;
      if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return fail("bad fraction");
      while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
    }
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
      ++i;
      if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
      if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return fail("bad exponent");
      while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
    }
    double v = std::strtod(s.substr(start, i - start).c_str(), nullptr);
    if (!std::isfinite(v)) return fail("number out of range");
    out->type = JsonValue::Type::Number;
    out->number_value = v;
    return true;
  }
  bool parse_literal(const char* lit, JsonValue* out, JsonValue::Type type, bool b) {
    size_t n = std::string(lit).size();
    if (s.compare(i, n, lit) != 0) return fail(std::string("bad literal, expected ") + lit);
    i += n;
    out->type = type;
    out->bool_value = b;
    return true;
  }
  bool value(JsonValue* out) {
    if (++depth > 200) return fail("nesting too deep");
    struct DepthGuard { int& d; ~DepthGuard() { --d; } } guard{depth};
    ws();
    if (i >= s.size()) return fail("unexpected end of input");
    char c = s[i];
    if (c == '{') {
      ++i;
      out->type = JsonValue::Type::Object;
      ws();
      if (i < s.size() && s[i] == '}') { ++i; return true; }
      for (;;) {
        ws();
        std::string key;
        if (!parse_string(&key)) return false;
        ws();
        if (i >= s.size() || s[i] != ':') return fail("expected ':' in object");
        ++i;
        JsonValue v;
        if (!value(&v)) return false;
        out->object_value.emplace_back(std::move(key), std::move(v));
        ws();
        if (i < s.size() && s[i] == ',') { ++i; continue; }
        if (i < s.size() && s[i] == '}') { ++i; return true; }
        return fail("expected ',' or '}' in object");
      }
    }
    if (c == '[') {
      ++i;
      out->type = JsonValue::Type::Array;
      ws();
      if (i < s.size() && s[i] == ']') { ++i; return true; }
      for (;;) {
        JsonValue v;
        if (!value(&v)) return false;
        out->array_value.push_back(std::move(v));
        ws();
        if (i < s.size() && s[i] == ',') { ++i; continue; }
        if (i < s.size() && s[i] == ']') { ++i; return true; }
        return fail("expected ',' or ']' in array");
      }
    }
    if (c == '"') {
      out->type = JsonValue::Type::String;
      return parse_string(&out->string_value);
    }
    if (c == 't') return parse_literal("true", out, JsonValue::Type::Bool, true);
    if (c == 'f') return parse_literal("false", out, JsonValue::Type::Bool, false);
    if (c == 'n') return parse_literal("null", out, JsonValue::Type::Null, false);
    if (c == '-' || (c >= '0' && c <= '9')) return parse_number(out);
    return fail("unexpected character");
  }
};

bool read_small_text_file(const std::string& path, std::string* out) {
  std::ifstream f(path, std::ios::binary);
  if (!f.is_open()) return false;
  std::ostringstream ss;
  ss << f.rdbuf();
  *out = ss.str();
  return true;
}

bool assign_io_field(const std::string& key, uint64_t v, ProcIoSnapshot* out) {
  if (key == "rchar") { out->rchar = v; out->rchar_found = true; return true; }
  if (key == "wchar") out->wchar = v;
  else if (key == "syscr") out->syscr = v;
  else if (key == "syscw") out->syscw = v;
  else if (key == "read_bytes") out->read_bytes = v;
  else if (key == "write_bytes") out->write_bytes = v;
  else if (key == "cancelled_write_bytes") out->cancelled_write_bytes = v;
  else return false;
  return true;
}

}  // namespace

const JsonValue* JsonValue::find(const std::string& key) const {
  if (type != Type::Object) return nullptr;
  for (const auto& kv : object_value) {
    if (kv.first == key) return &kv.second;
  }
  return nullptr;
}

bool JsonValue::get_double(const std::string& key, double* out) const {
  const JsonValue* v = find(key);
  if (!v || v->type != Type::Number) return false;
  *out = v->number_value;
  return true;
}

bool JsonValue::get_u64(const std::string& key, uint64_t* out) const {
  double d = 0.0;
  if (!get_double(key, &d) || d < 0.0 || !std::isfinite(d)) return false;
  *out = static_cast<uint64_t>(std::llround(d));
  return true;
}

bool JsonValue::get_i64(const std::string& key, int64_t* out) const {
  double d = 0.0;
  if (!get_double(key, &d) || !std::isfinite(d)) return false;
  *out = static_cast<int64_t>(std::llround(d));
  return true;
}

bool JsonValue::get_bool(const std::string& key, bool* out) const {
  const JsonValue* v = find(key);
  if (!v || v->type != Type::Bool) return false;
  *out = v->bool_value;
  return true;
}

bool JsonValue::get_string(const std::string& key, std::string* out) const {
  const JsonValue* v = find(key);
  if (!v || v->type != Type::String) return false;
  *out = v->string_value;
  return true;
}

bool parse_json_prefix(const std::string& text, size_t pos, JsonValue* out, size_t* consumed,
                       std::string* err) {
  if (err) err->clear();
  JsonParser p{text, pos, err, 0};
  JsonValue v;
  if (!p.value(&v)) return false;
  *out = std::move(v);
  if (consumed) *consumed = p.i;
  return true;
}

bool parse_json(const std::string& text, JsonValue* out, std::string* err) {
  if (err) err->clear();
  size_t consumed = 0;
  if (!parse_json_prefix(text, 0, out, &consumed, err)) return false;
  size_t i = consumed;
  while (i < text.size() && (text[i] == ' ' || text[i] == '\t' || text[i] == '\n' || text[i] == '\r')) ++i;
  if (i != text.size()) {
    if (err) *err = "trailing content after JSON value at offset " + std::to_string(i);
    return false;
  }
  return true;
}

bool parse_proc_io_text(const std::string& text, ProcIoSnapshot* out) {
  ProcIoSnapshot snap;
  std::istringstream iss(text);
  std::string line;
  while (std::getline(iss, line)) {
    std::string key;
    uint64_t v = 0;
    std::istringstream ls(line);
    if (!(ls >> key >> v)) continue;
    if (!key.empty() && key.back() == ':') key.pop_back();
    else continue;
    assign_io_field(key, v, &snap);
  }
  snap.ok = snap.rchar_found;
  *out = snap;
  return snap.ok;
}

bool read_proc_io_for_pid(int pid, ProcIoSnapshot* out, std::string* err) {
  std::string text;
  const std::string path = "/proc/" + std::to_string(pid) + "/io";
  if (!read_small_text_file(path, &text)) {
    if (err) *err = "cannot read " + path;
    return false;
  }
  if (!parse_proc_io_text(text, out)) {
    if (err) *err = "missing rchar in " + path;
    return false;
  }
  return true;
}

bool read_proc_io_self(ProcIoSnapshot* out, std::string* err) {
  std::string text;
  if (!read_small_text_file("/proc/self/io", &text)) {
    if (err) *err = "cannot read /proc/self/io";
    return false;
  }
  if (!parse_proc_io_text(text, out)) {
    if (err) *err = "missing rchar in /proc/self/io";
    return false;
  }
  return true;
}

JsonObject proc_io_to_json(const ProcIoSnapshot& snap) {
  JsonObject j;
  j.u64("rchar", snap.rchar)
      .u64("wchar", snap.wchar)
      .u64("syscr", snap.syscr)
      .u64("syscw", snap.syscw)
      .u64("read_bytes", snap.read_bytes)
      .u64("write_bytes", snap.write_bytes)
      .u64("cancelled_write_bytes", snap.cancelled_write_bytes)
      .boolean("rchar_found", snap.rchar_found)
      .boolean("ok", snap.ok);
  return j;
}

void GgufReadTracker::mark_fd_closed(uint64_t current_rchar) {
  baseline_rchar = current_rchar;
  baseline_set = true;
  gguf_fd_closed = true;
}

uint64_t GgufReadTracker::post_boot_read_bytes(uint64_t current_rchar) const {
  if (!baseline_set || current_rchar <= baseline_rchar) return 0;
  return current_rchar - baseline_rchar;
}

JsonObject GgufReadTracker::to_json(uint64_t current_rchar) const {
  JsonObject j;
  j.boolean("gguf_fd_closed", gguf_fd_closed)
      .u64("gguf_post_boot_read_bytes", post_boot_read_bytes(current_rchar))
      .u64("gguf_rchar_baseline", baseline_rchar);
  return j;
}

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
