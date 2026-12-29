#include "layer_tap.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>

namespace t4x2 {

namespace {
std::string fmt_num(double v) {
  if (!std::isfinite(v)) return "null";
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.9g", v);
  return buf;
}

}  // namespace

LayerTap::LayerTap(int layer, ResidencyClass residency)
    : layer_(layer), residency_(residency) {}

void LayerTap::configure(int layer, ResidencyClass residency) {
  layer_ = layer;
  residency_ = residency;
}

TensorStats LayerTap::compute_stats(const float* data, size_t count) {
  TensorStats s;
  s.count = count;
  if (!data || count == 0) return s;
  double sumsq = 0.0;
  double max_abs = 0.0;
  for (size_t i = 0; i < count; ++i) {
    float v = data[i];
    if (i < 8) s.first8[i] = v;
    if (std::isnan(v)) {
      ++s.nan_count;
      continue;
    }
    if (std::isinf(v)) {
      ++s.inf_count;
      continue;
    }
    double d = static_cast<double>(v);
    sumsq += d * d;
    double a = std::fabs(d);
    if (a > max_abs) max_abs = a;
  }
  s.l2 = std::sqrt(sumsq);
  s.max_abs = max_abs;
  return s;
}

bool LayerTap::has_nonfinite(const TensorStats& stats) {
  return stats.nan_count > 0 || stats.inf_count > 0;
}

double LayerTap::relative_l2_limit() { return kTapRelativeL2Limit; }

double LayerTap::max_abs_limit(ResidencyClass residency) {
  return residency == ResidencyClass::Resident ? kTapMaxAbsLimitResident
                                               : kTapMaxAbsLimitSpilled;
}

LayerTapResult LayerTap::compare(const float* actual, const float* reference, size_t count,
                                 ResidencyClass residency) const {
  LayerTapResult res;
  res.layer = layer_;
  res.residency = residency;
  res.relative_l2_limit = relative_l2_limit();
  res.max_abs_limit = max_abs_limit(residency);
  if (!actual || !reference || count == 0) {
    res.ok = false;
    res.error = "empty tensor or null pointer at layer " + std::to_string(layer_);
    return res;
  }
  res.stats = compute_stats(actual, count);
  TensorStats ref = compute_stats(reference, count);
  if (has_nonfinite(res.stats)) {
    res.ok = false;
    res.error = "non-finite tensor (NaN/Inf) at layer " + std::to_string(layer_) + ": NaN=" +
                std::to_string(res.stats.nan_count) + " Inf=" + std::to_string(res.stats.inf_count);
    return res;
  }
  if (has_nonfinite(ref)) {
    res.ok = false;
    res.error = "non-finite reference (NaN/Inf) at layer " + std::to_string(layer_) +
                ": NaN=" + std::to_string(ref.nan_count) + " Inf=" + std::to_string(ref.inf_count);
    return res;
  }

  double diff_sumsq = 0.0;
  double max_abs_diff = 0.0;
  for (size_t i = 0; i < count; ++i) {
    double d = static_cast<double>(actual[i]) - static_cast<double>(reference[i]);
    diff_sumsq += d * d;
    double a = std::fabs(d);
    if (a > max_abs_diff) max_abs_diff = a;
  }
  const double diff_l2 = std::sqrt(diff_sumsq);
  res.max_abs_diff = max_abs_diff;
  if (ref.l2 > 0.0) {
    res.relative_l2 = diff_l2 / ref.l2;
  } else {
    res.relative_l2 = (diff_l2 == 0.0) ? 0.0 : std::numeric_limits<double>::infinity();
  }

  const bool rel_ok = res.relative_l2 <= res.relative_l2_limit;
  const bool max_ok = res.max_abs_diff <= res.max_abs_limit;
  if (!rel_ok || !max_ok) {
    res.ok = false;
    std::string msg = "layer " + std::to_string(layer_) + " numeric bound breach:";
    if (!rel_ok) {
      msg += " relative_L2=" + fmt_num(res.relative_l2) + " > " +
             fmt_num(res.relative_l2_limit);
    }
    if (!max_ok) {
      msg += std::string(rel_ok ? "" : ";") + " max_abs=" + fmt_num(res.max_abs_diff) + " > " +
             fmt_num(res.max_abs_limit) +
             (residency == ResidencyClass::Resident ? " (resident)" : " (spilled)");
    }
    res.error = msg;
    return res;
  }
  res.ok = true;
  res.error.clear();
  return res;
}

LayerTapResult LayerTap::evaluate(const float* actual, const float* reference,
                                  size_t count) const {
  return compare(actual, reference, count, residency_);
}

std::string LayerTap::serialize(const LayerTapResult& r) const {
  JsonObject j;
  j.i32("layer", r.layer)
      .str("residency", r.residency == ResidencyClass::Resident ? "resident" : "spilled")
      .boolean("ok", r.ok)
      .u64("count", r.stats.count)
      .raw("l2", fmt_num(r.stats.l2))
      .raw("max_abs", fmt_num(r.stats.max_abs))
      .u64("nan_count", r.stats.nan_count)
      .u64("inf_count", r.stats.inf_count)
      .raw("first8", std::string("[") + fmt_num(r.stats.first8[0]) + "," +
                         fmt_num(r.stats.first8[1]) + "," + fmt_num(r.stats.first8[2]) + "," +
                         fmt_num(r.stats.first8[3]) + "," + fmt_num(r.stats.first8[4]) + "," +
                         fmt_num(r.stats.first8[5]) + "," + fmt_num(r.stats.first8[6]) + "," +
                         fmt_num(r.stats.first8[7]) + "]")
      .raw("relative_l2", fmt_num(r.relative_l2))
      .raw("max_abs_diff", fmt_num(r.max_abs_diff))
      .raw("relative_l2_limit", fmt_num(r.relative_l2_limit))
      .raw("max_abs_limit", fmt_num(r.max_abs_limit))
      .str("error", r.error);
  return j.dump();
}

bool LayerTap::write_dump(const std::string& path, const LayerTapResult& result,
                          std::string* err) const {
  if (has_nonfinite(result.stats)) {
    if (err) *err = "refusing to dump non-finite tensor at layer " + std::to_string(result.layer);
    return false;
  }
  std::string line = serialize(result) + "\n";
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  if (!f.is_open()) {
    if (err) *err = "failed to open dump path: " + path;
    return false;
  }
  f.write(line.data(), static_cast<std::streamsize>(line.size()));
  f.flush();
  if (!f) {
    if (err) *err = "failed writing dump path: " + path;
    return false;
  }
  if (err) err->clear();
  return true;
}

void LayerTap::set_eval_callback(t4x2_eval_callback_fn cb, void* user_data) {
  cb_ = cb;
  cb_user_data_ = user_data;
}

bool LayerTap::invoke_eval_callback(int layer, const float* data, size_t count,
                                    t4x2_layer_tap_result_t* out) const {
  if (!out) return false;
  std::memset(out, 0, sizeof(*out));
  if (!cb_) {
    std::snprintf(out->error, sizeof(out->error), "no eval callback registered");
    return false;
  }
  int rc = cb_(cb_user_data_, layer, data, count, out);
  return rc == 0 && out->ok != 0;
}

}  // namespace t4x2

extern "C" int t4x2_layer_tap_eval_cb(void* user_data, int layer, const float* data,
                                      size_t count, t4x2_layer_tap_result_t* out) {
  (void)user_data;
  if (!out) return 1;
  std::memset(out, 0, sizeof(*out));
  out->layer = layer;
  if (!data || count == 0) {
    out->ok = 0;
    std::snprintf(out->error, sizeof(out->error), "empty tensor at layer %d", layer);
    return 1;
  }
  t4x2::TensorStats s = t4x2::LayerTap::compute_stats(data, count);
  out->l2 = s.l2;
  out->max_abs = s.max_abs;
  out->nan_count = s.nan_count;
  out->inf_count = s.inf_count;
  for (int i = 0; i < 8; ++i) out->first8[i] = s.first8[i];
  if (s.nan_count > 0 || s.inf_count > 0) {
    out->ok = 0;
    std::snprintf(out->error, sizeof(out->error),
                  "non-finite tensor at layer %d (NaN=%llu Inf=%llu)", layer,
                  static_cast<unsigned long long>(s.nan_count),
                  static_cast<unsigned long long>(s.inf_count));
    return 1;
  }
  out->ok = 1;
  out->error[0] = '\0';
  return 0;
}
