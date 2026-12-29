#pragma once

#include <cstdint>
#include <string>

#include "telemetry.hpp"

namespace t4x2 {

enum class WaterfallBucket : int {
  Trunk = 0,
  ResidentExperts = 1,
  PeerComm = 2,
  ExposedPcieH2d = 3,
  CpuLaunchSync = 4,
  Other = 5,
  Count = 6,
};

enum class StepPhase { PP = 0, TG = 1 };

const char* waterfall_bucket_name(WaterfallBucket bucket);
const char* step_phase_name(StepPhase phase);

struct CachePhaseStats {
  uint64_t expert_access_count = 0;
  uint64_t expert_hit_count = 0;
  uint64_t expert_access_bytes = 0;
  uint64_t expert_hit_bytes = 0;
  uint64_t per_gpu_access_count[2] = {0, 0};
  uint64_t per_gpu_hit_count[2] = {0, 0};
  uint64_t h2d_miss_bytes = 0;
  uint64_t hot_eviction_on_miss_count = 0;
  uint64_t spilled_expert_cpu_fallback_count = 0;
  uint64_t graph_recapture_count = 0;
  uint64_t sync_counter = 0;
  // Live-counter wiring state. The four counters above plus the fields below
  // are only meaningful when populated from a live T4X2_OBS_MOE producer;
  // `has_*` flags / `counters_wired` keep unwired zeros from masquerading as
  // measured zeros in emitted JSON (null + counters_wired:false instead).
  bool counters_wired = false;
  bool has_sync_counter = false;
  bool has_graph_recapture_count = false;
  bool has_spilled_expert_cpu_fallback_count = false;
  bool has_hot_eviction_on_miss_count = false;
  double exposed_h2d_ms = 0.0;
  bool has_exposed_h2d_ms = false;
  uint64_t sched_copy_misses = 0;
  uint64_t sched_copy_miss_bytes = 0;
  bool has_sched_copy_misses = false;
  bool gguf_fd_closed = false;
  bool has_gguf_fd_closed = false;
  uint64_t gguf_post_boot_read_bytes = 0;
  bool has_gguf_post_boot_read_bytes = false;
  // Optional externally reported percentages (e.g. T4X2_OBS_MOE lines); <0 = derive.
  double reported_hit_pct_count = -1.0;
  double reported_hit_pct_bytes = -1.0;
  double reported_per_gpu_hit_pct[2] = {-1.0, -1.0};
};

// 100%-sum CUDA event waterfall with pp/tg cache hit accounting.
class WaterfallTracker {
 public:
  static constexpr double kSumTolerance = 0.005;

  WaterfallTracker();

  void reset();
  bool add_bucket(WaterfallBucket bucket, double ms);
  bool add_hidden_h2d(double ms);
  // Folds residue <= 0.5% of wall_ms into `other`; larger residue/overshoot fails.
  bool finalize(double wall_ms, std::string* err = nullptr);

  bool invariant_ok() const { return invariant_ok_; }
  double wall_ms() const { return wall_ms_; }
  double hidden_h2d_ms() const { return hidden_h2d_ms_; }
  double bucket_ms(WaterfallBucket bucket) const;
  double float_bucket_ms(WaterfallBucket bucket) const;
  double sum_buckets_ms() const;
  double other_ms() const;
  const std::string& error() const { return error_; }

  void record_cache_access(StepPhase phase, int gpu, uint64_t bytes, bool hit);
  void add_h2d_miss_bytes(StepPhase phase, uint64_t bytes);
  void set_moe_obs_snapshot(StepPhase phase, uint64_t hit_count, uint64_t hit_bytes,
                            double hit_pct_count, double hit_pct_bytes, double per_gpu0,
                            double per_gpu1, uint64_t h2d_miss_bytes);
  // Populates the 4 live counters plus exposed/sched-copy/GGUF fields from a
  // live producer snapshot (see apply_t4x2_obs_moe for the JSON contract).
  void set_live_counters(StepPhase phase, uint64_t sync_counter, uint64_t graph_recapture_count,
                         uint64_t spilled_expert_cpu_fallback_count,
                         uint64_t hot_eviction_on_miss_count, double exposed_h2d_ms,
                         uint64_t sched_copy_misses, uint64_t sched_copy_miss_bytes,
                         bool gguf_fd_closed, uint64_t gguf_post_boot_read_bytes);
  // Parses one T4X2_OBS_MOE JSON line/contract object and wires tg/pp hit and
  // miss counters plus all live-counter fields. Returns false (no state
  // change to counters) when the JSON object is absent or malformed.
  bool apply_t4x2_obs_moe(const std::string& line);
  const CachePhaseStats& cache(StepPhase phase) const;
  CachePhaseStats& cache_mut(StepPhase phase);

  static double hit_pct_count(const CachePhaseStats& stats);
  static double hit_pct_bytes(const CachePhaseStats& stats);
  static double per_gpu_hit_pct(const CachePhaseStats& stats, int gpu);

  JsonObject waterfall_json() const;
  JsonObject cache_json(StepPhase phase) const;
  JsonObject to_step_profile_json(StepPhase phase) const;

 private:
  double buckets_[static_cast<int>(WaterfallBucket::Count)] = {0};
  double wall_ms_ = 0.0;
  double hidden_h2d_ms_ = 0.0;
  bool finalized_ = false;
  bool invariant_ok_ = false;
  std::string error_;
  CachePhaseStats cache_[2];
};

}  // namespace t4x2
