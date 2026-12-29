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
      .u64("h2d_miss_bytes", s.h2d_miss_bytes)
      .u64("hot_eviction_on_miss_count", s.hot_eviction_on_miss_count)
      .u64("spilled_expert_cpu_fallback_count", s.spilled_expert_cpu_fallback_count)
      .u64("graph_recapture_count", s.graph_recapture_count)
      .u64("sync_counter", s.sync_counter);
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
      .u64("h2d_miss_bytes", s.h2d_miss_bytes)
      .u64("hot_eviction_on_miss_count", s.hot_eviction_on_miss_count)
      .u64("spilled_expert_cpu_fallback_count", s.spilled_expert_cpu_fallback_count)
      .u64("graph_recapture_count", s.graph_recapture_count)
      .u64("sync_counter", s.sync_counter);
  return j;
}

}  // namespace t4x2
