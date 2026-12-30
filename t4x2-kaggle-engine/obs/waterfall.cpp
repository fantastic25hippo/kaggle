#include "waterfall.hpp"

#include <algorithm>
#include <cmath>

namespace t4x2 {

const char* waterfall_bucket_name(WaterfallBucket bucket) {
  switch (bucket) {
    case WaterfallBucket::Trunk:
      return "trunk";
    case WaterfallBucket::ResidentExperts:
      return "resident_experts";
    case WaterfallBucket::PeerComm:
      return "peer_comm";
    case WaterfallBucket::ExposedPcieH2d:
      return "exposed_pcie_h2d";
    case WaterfallBucket::CpuLaunchSync:
      return "cpu_launch_sync";
    case WaterfallBucket::Other:
      return "other";
    case WaterfallBucket::Count:
      break;
  }
  return "other";
}

const char* step_phase_name(StepPhase phase) {
  return phase == StepPhase::PP ? "pp" : "tg";
}

WaterfallTracker::WaterfallTracker() { reset(); }

void WaterfallTracker::reset() {
  for (double& b : buckets_) b = 0.0;
  wall_ms_ = 0.0;
  hidden_h2d_ms_ = 0.0;
  finalized_ = false;
  invariant_ok_ = false;
  error_.clear();
  cache_[0] = CachePhaseStats{};
  cache_[1] = CachePhaseStats{};
}

bool WaterfallTracker::add_bucket(WaterfallBucket bucket, double ms) {
  int idx = static_cast<int>(bucket);
  if (idx < 0 || idx >= static_cast<int>(WaterfallBucket::Count)) return false;
  if (!std::isfinite(ms) || ms < 0.0) {
    error_ = "waterfall: invalid bucket duration";
    invariant_ok_ = false;
    return false;
  }
  buckets_[idx] += ms;
  finalized_ = false;
  return true;
}

bool WaterfallTracker::add_hidden_h2d(double ms) {
  if (!std::isfinite(ms) || ms < 0.0) {
    error_ = "waterfall: invalid hidden_h2d_ms";
    return false;
  }
  hidden_h2d_ms_ += ms;
  return true;
}

double WaterfallTracker::bucket_ms(WaterfallBucket bucket) const {
  int idx = static_cast<int>(bucket);
  if (idx < 0 || idx >= static_cast<int>(WaterfallBucket::Count)) return 0.0;
  return buckets_[idx];
}

double WaterfallTracker::float_bucket_ms(WaterfallBucket bucket) const {
  return bucket_ms(bucket);
}

double WaterfallTracker::sum_buckets_ms() const {
  double s = 0.0;
  for (double b : buckets_) s += b;
  return s;
}

double WaterfallTracker::other_ms() const {
  return buckets_[static_cast<int>(WaterfallBucket::Other)];
}

bool WaterfallTracker::finalize(double wall_ms, std::string* err) {
  error_.clear();
  invariant_ok_ = false;
  finalized_ = false;
  if (!std::isfinite(wall_ms) || wall_ms <= 0.0) {
    error_ = "waterfall invariant failed: invalid wall_ms (must be finite > 0; 0.5% (0.005) tolerance)";
    if (err) *err = error_;
    return false;
  }
  wall_ms_ = wall_ms;
  const double sum = sum_buckets_ms();
  const double residue = wall_ms_ - sum;
  const double tolerance_ms = wall_ms_ * kSumTolerance;
  if (residue < 0.0) {
    error_ = "waterfall invariant failed: bucket sum " + std::to_string(sum) +
             " exceeds wall_ms " + std::to_string(wall_ms) +
             " (0.5% (0.005) tolerance)";
    if (err) *err = error_;
    return false;
  }
  if (residue > tolerance_ms) {
    error_ = "waterfall invariant failed: residue " + std::to_string(residue) +
             " ms exceeds 0.5% (0.005) tolerance of wall_ms " + std::to_string(wall_ms);
    if (err) *err = error_;
    return false;
  }
  buckets_[static_cast<int>(WaterfallBucket::Other)] += residue;
  finalized_ = true;
  invariant_ok_ = std::fabs(sum_buckets_ms() - wall_ms_) / wall_ms_ <= kSumTolerance;
  if (!invariant_ok_) {
    error_ = "waterfall invariant failed: post-fold sum check exceeded 0.5% (0.005) tolerance";
    if (err) *err = error_;
    return false;
  }
  return true;
}

void WaterfallTracker::record_cache_access(StepPhase phase, int gpu, uint64_t bytes, bool hit) {
  if (gpu < 0 || gpu >= 2) return;
  CachePhaseStats& s = cache_[static_cast<int>(phase)];
  ++s.expert_access_count;
  s.expert_access_bytes += bytes;
  ++s.per_gpu_access_count[gpu];
  if (hit) {
    ++s.expert_hit_count;
    s.expert_hit_bytes += bytes;
    ++s.per_gpu_hit_count[gpu];
  } else {
    s.h2d_miss_bytes += bytes;
  }
}

void WaterfallTracker::add_h2d_miss_bytes(StepPhase phase, uint64_t bytes) {
  cache_[static_cast<int>(phase)].h2d_miss_bytes += bytes;
}

void WaterfallTracker::set_moe_obs_snapshot(StepPhase phase, uint64_t hit_count,
                                            uint64_t hit_bytes, double hit_pct_count,
                                            double hit_pct_bytes, double per_gpu0,
                                            double per_gpu1, uint64_t h2d_miss_bytes) {
  CachePhaseStats& s = cache_[static_cast<int>(phase)];
  s.expert_hit_count = hit_count;
  s.expert_hit_bytes = hit_bytes;
  s.h2d_miss_bytes = h2d_miss_bytes;
  s.reported_hit_pct_count = hit_pct_count;
  s.reported_hit_pct_bytes = hit_pct_bytes;
  s.reported_per_gpu_hit_pct[0] = per_gpu0;
  s.reported_per_gpu_hit_pct[1] = per_gpu1;
  const double access_bytes =
      hit_pct_bytes > 1e-9 ? static_cast<double>(hit_bytes) * 100.0 / hit_pct_bytes
                           : static_cast<double>(hit_bytes + h2d_miss_bytes);
  s.expert_access_bytes = static_cast<uint64_t>(std::llround(access_bytes));
  s.expert_access_count = hit_count;
  s.per_gpu_access_count[0] = 10000;
  s.per_gpu_hit_count[0] = static_cast<uint64_t>(std::llround(std::max(0.0, per_gpu0) * 100.0));
  s.per_gpu_access_count[1] = 10000;
  s.per_gpu_hit_count[1] = static_cast<uint64_t>(std::llround(std::max(0.0, per_gpu1) * 100.0));
}

namespace {

void emit_live_counters(JsonObject& j, const CachePhaseStats& s) {
  j.boolean("counters_wired", s.counters_wired);
  if (s.has_sync_counter) j.u64("sync_counter", s.sync_counter); else j.null("sync_counter");
  if (s.has_graph_recapture_count) j.u64("graph_recapture_count", s.graph_recapture_count);
  else j.null("graph_recapture_count");
  if (s.has_spilled_expert_cpu_fallback_count)
    j.u64("spilled_expert_cpu_fallback_count", s.spilled_expert_cpu_fallback_count);
  else j.null("spilled_expert_cpu_fallback_count");
  if (s.has_hot_eviction_on_miss_count)
    j.u64("hot_eviction_on_miss_count", s.hot_eviction_on_miss_count);
  else j.null("hot_eviction_on_miss_count");
  if (s.has_exposed_h2d_ms) j.dbl("exposed_h2d_ms", s.exposed_h2d_ms);
  else j.null("exposed_h2d_ms");
  if (s.has_sched_copy_misses) {
    j.u64("sched_copy_misses", s.sched_copy_misses)
        .u64("sched_copy_miss_bytes", s.sched_copy_miss_bytes);
  } else {
    j.null("sched_copy_misses").null("sched_copy_miss_bytes");
  }
  if (s.has_gguf_fd_closed) j.boolean("gguf_fd_closed", s.gguf_fd_closed);
  else j.null("gguf_fd_closed");
  if (s.has_gguf_post_boot_read_bytes)
    j.u64("gguf_post_boot_read_bytes", s.gguf_post_boot_read_bytes);
  else j.null("gguf_post_boot_read_bytes");
}

}  // namespace

void WaterfallTracker::set_live_counters(StepPhase phase, uint64_t sync_counter,
                                         uint64_t graph_recapture_count,
                                         uint64_t spilled_expert_cpu_fallback_count,
                                         uint64_t hot_eviction_on_miss_count,
                                         double exposed_h2d_ms, uint64_t sched_copy_misses,
                                         uint64_t sched_copy_miss_bytes, bool gguf_fd_closed,
                                         uint64_t gguf_post_boot_read_bytes) {
  CachePhaseStats& s = cache_[static_cast<int>(phase)];
  s.sync_counter = sync_counter;
  s.has_sync_counter = true;
  s.graph_recapture_count = graph_recapture_count;
  s.has_graph_recapture_count = true;
  s.spilled_expert_cpu_fallback_count = spilled_expert_cpu_fallback_count;
  s.has_spilled_expert_cpu_fallback_count = true;
  s.hot_eviction_on_miss_count = hot_eviction_on_miss_count;
  s.has_hot_eviction_on_miss_count = true;
  s.exposed_h2d_ms = exposed_h2d_ms;
  s.has_exposed_h2d_ms = true;
  s.sched_copy_misses = sched_copy_misses;
  s.sched_copy_miss_bytes = sched_copy_miss_bytes;
  s.has_sched_copy_misses = true;
  s.gguf_fd_closed = gguf_fd_closed;
  s.has_gguf_fd_closed = true;
  s.gguf_post_boot_read_bytes = gguf_post_boot_read_bytes;
  s.has_gguf_post_boot_read_bytes = true;
  s.counters_wired = true;
}

bool WaterfallTracker::apply_t4x2_obs_moe(const std::string& line) {
  size_t pos = line.find('{');
  if (pos == std::string::npos) return false;
  JsonValue root;
  size_t consumed = 0;
  std::string err;
  if (!parse_json_prefix(line, pos, &root, &consumed, &err)) return false;
  if (root.type != JsonValue::Type::Object) return false;

  auto apply_phase = [&](StepPhase phase, const char* hits_key, const char* misses_key,
                         const char* miss_bytes_key) {
    CachePhaseStats& s = cache_[static_cast<int>(phase)];
    uint64_t hits = 0, misses = 0, miss_bytes = 0;
    const bool has_hits = root.get_u64(hits_key, &hits);
    const bool has_misses = root.get_u64(misses_key, &misses);
    if (has_hits) s.expert_hit_count = hits;
    if (has_hits && has_misses) s.expert_access_count = hits + misses;
    if (root.get_u64(miss_bytes_key, &miss_bytes)) s.h2d_miss_bytes = miss_bytes;
  };
  apply_phase(StepPhase::TG, "tg_hits", "tg_misses", "tg_miss_bytes");
  apply_phase(StepPhase::PP, "pp_hits", "pp_misses", "pp_miss_bytes");

  uint64_t sync_counter = 0, graph_recapture = 0, spilled = 0, hot_eviction = 0;
  const bool has_sync = root.get_u64("sync_counter", &sync_counter);
  const bool has_graph = root.get_u64("graph_recapture_count", &graph_recapture);
  const bool has_spilled = root.get_u64("spilled_expert_cpu_fallback_count", &spilled);
  const bool has_hot = root.get_u64("hot_eviction_on_miss_count", &hot_eviction);
  double exposed_ms = 0.0;
  const bool has_exposed = root.get_double("exposed_h2d_ms", &exposed_ms);
  uint64_t sched_misses = 0, sched_miss_bytes = 0;
  const bool has_sched = root.get_u64("sched_copy_misses", &sched_misses);
  root.get_u64("sched_copy_miss_bytes", &sched_miss_bytes);
  bool gguf_closed = false;
  const bool has_closed = root.get_bool("gguf_fd_closed", &gguf_closed);
  uint64_t gguf_post = 0;
  const bool has_gguf_post = root.get_u64("gguf_post_boot_read_bytes", &gguf_post);

  for (int pi = 0; pi < 2; ++pi) {
    CachePhaseStats& s = cache_[pi];
    if (has_sync) { s.sync_counter = sync_counter; s.has_sync_counter = true; }
    if (has_graph) { s.graph_recapture_count = graph_recapture; s.has_graph_recapture_count = true; }
    if (has_spilled) {
      s.spilled_expert_cpu_fallback_count = spilled;
      s.has_spilled_expert_cpu_fallback_count = true;
    }
    if (has_hot) { s.hot_eviction_on_miss_count = hot_eviction; s.has_hot_eviction_on_miss_count = true; }
    if (has_exposed) { s.exposed_h2d_ms = exposed_ms; s.has_exposed_h2d_ms = true; }
    if (has_sched) {
      s.sched_copy_misses = sched_misses;
      s.sched_copy_miss_bytes = sched_miss_bytes;
      s.has_sched_copy_misses = true;
    }
    if (has_closed) { s.gguf_fd_closed = gguf_closed; s.has_gguf_fd_closed = true; }
    if (has_gguf_post) {
      s.gguf_post_boot_read_bytes = gguf_post;
      s.has_gguf_post_boot_read_bytes = true;
    }
    s.counters_wired = s.has_sync_counter && s.has_graph_recapture_count &&
                       s.has_spilled_expert_cpu_fallback_count && s.has_hot_eviction_on_miss_count;
  }
  return true;
}

const CachePhaseStats& WaterfallTracker::cache(StepPhase phase) const {
  return cache_[static_cast<int>(phase)];
}

CachePhaseStats& WaterfallTracker::cache_mut(StepPhase phase) {
  return cache_[static_cast<int>(phase)];
}

double WaterfallTracker::hit_pct_count(const CachePhaseStats& stats) {
  if (stats.reported_hit_pct_count >= 0.0) return stats.reported_hit_pct_count;
  if (stats.expert_access_count == 0) return 0.0;
  return 100.0 * static_cast<double>(stats.expert_hit_count) /
         static_cast<double>(stats.expert_access_count);
}

double WaterfallTracker::hit_pct_bytes(const CachePhaseStats& stats) {
  if (stats.reported_hit_pct_bytes >= 0.0) return stats.reported_hit_pct_bytes;
  if (stats.expert_access_bytes == 0) return 0.0;
  return 100.0 * static_cast<double>(stats.expert_hit_bytes) /
         static_cast<double>(stats.expert_access_bytes);
}

double WaterfallTracker::per_gpu_hit_pct(const CachePhaseStats& stats, int gpu) {
  if (gpu < 0 || gpu >= 2) return 0.0;
  if (stats.reported_per_gpu_hit_pct[gpu] >= 0.0) return stats.reported_per_gpu_hit_pct[gpu];
  if (stats.per_gpu_access_count[gpu] == 0) return 0.0;
  return 100.0 * static_cast<double>(stats.per_gpu_hit_count[gpu]) /
         static_cast<double>(stats.per_gpu_access_count[gpu]);
}

JsonObject WaterfallTracker::waterfall_json() const {
  JsonObject buckets;
  for (int i = 0; i < static_cast<int>(WaterfallBucket::Count); ++i) {
    buckets.dbl(waterfall_bucket_name(static_cast<WaterfallBucket>(i)), buckets_[i]);
  }
  JsonObject j;
  j.raw("buckets", buckets.dump())
      .dbl("wall_ms", wall_ms_)
      .dbl("hidden_h2d_ms", hidden_h2d_ms_)
      .dbl("sum_buckets_ms", sum_buckets_ms())
      .boolean("invariant_ok", invariant_ok_)
      .str("error", error_);
  return j;
}

JsonObject WaterfallTracker::cache_json(StepPhase phase) const {
  const CachePhaseStats& s = cache_[static_cast<int>(phase)];
  JsonObject j;
  j.str("phase", step_phase_name(phase))
      .u64("expert_access_count", s.expert_access_count)
      .u64("expert_hit_count", s.expert_hit_count)
      .u64("expert_access_bytes", s.expert_access_bytes)
      .u64("expert_hit_bytes", s.expert_hit_bytes)
      .dbl("global_hit_pct_count", hit_pct_count(s))
      .dbl("global_hit_pct_bytes", hit_pct_bytes(s))
      .dbl_array("per_gpu_hit_pct",
                 {per_gpu_hit_pct(s, 0), per_gpu_hit_pct(s, 1)})
      .u64("h2d_miss_bytes", s.h2d_miss_bytes);
  emit_live_counters(j, s);
  return j;
}

JsonObject WaterfallTracker::to_step_profile_json(StepPhase phase) const {
  JsonObject buckets;
  for (int i = 0; i < static_cast<int>(WaterfallBucket::Count); ++i) {
    buckets.dbl(waterfall_bucket_name(static_cast<WaterfallBucket>(i)), buckets_[i]);
  }
  const CachePhaseStats& s = cache_[static_cast<int>(phase)];
  JsonObject j;
  j.str("phase", step_phase_name(phase))
      .dbl("wall_ms", wall_ms_)
      .dbl("hidden_h2d_ms", hidden_h2d_ms_)
      .raw("buckets", buckets.dump())
      .dbl("sum_buckets_ms", sum_buckets_ms())
      .boolean("invariant_ok", invariant_ok_)
      .str("waterfall_error", error_)
      .u64("expert_access_count", s.expert_access_count)
      .u64("expert_hit_count", s.expert_hit_count)
      .u64("expert_access_bytes", s.expert_access_bytes)
      .u64("expert_hit_bytes", s.expert_hit_bytes)
      .dbl("global_hit_pct_count", hit_pct_count(s))
      .dbl("global_hit_pct_bytes", hit_pct_bytes(s))
      .dbl_array("per_gpu_hit_pct",
                 {per_gpu_hit_pct(s, 0), per_gpu_hit_pct(s, 1)})
      .u64("h2d_miss_bytes", s.h2d_miss_bytes);
  emit_live_counters(j, s);
  return j;
}

}  // namespace t4x2
