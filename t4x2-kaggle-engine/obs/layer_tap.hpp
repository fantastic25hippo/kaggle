#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

#include "telemetry.hpp"

extern "C" {

typedef struct t4x2_layer_tap_result {
  int layer;
  double l2;
  double max_abs;
  unsigned long long nan_count;
  unsigned long long inf_count;
  float first8[8];
  int ok;
  char error[256];
} t4x2_layer_tap_result_t;

// C-ABI hook matching a llama.cpp/ggml eval callback shape. Returns 0 on
// finite tensor, non-zero on NaN/Inf or invalid input.
typedef int (*t4x2_eval_callback_fn)(void* user_data, int layer, const float* data,
                                     size_t count, t4x2_layer_tap_result_t* out);

int t4x2_layer_tap_eval_cb(void* user_data, int layer, const float* data, size_t count,
                           t4x2_layer_tap_result_t* out);

}  // extern "C"

namespace t4x2 {

enum class ResidencyClass { Resident, Spilled };

constexpr double kTapRelativeL2Limit = 1e-2;
constexpr double kTapMaxAbsLimitSpilled = 5e-2;
constexpr double kTapMaxAbsLimitResident = 1e-3;

struct TensorStats {
  double l2 = 0.0;
  double max_abs = 0.0;
  uint64_t nan_count = 0;
  uint64_t inf_count = 0;
  std::array<float, 8> first8{};
  uint64_t count = 0;
};

struct LayerTapResult {
  bool ok = false;
  int layer = -1;
  ResidencyClass residency = ResidencyClass::Spilled;
  TensorStats stats;
  double relative_l2 = 0.0;
  double max_abs_diff = 0.0;
  double relative_l2_limit = kTapRelativeL2Limit;
  double max_abs_limit = kTapMaxAbsLimitSpilled;
  std::string error;
};

// Deterministic --dump-layer tensor tap with numeric-bound assertions.
class LayerTap {
 public:
  LayerTap() = default;
  explicit LayerTap(int layer, ResidencyClass residency = ResidencyClass::Spilled);

  void configure(int layer, ResidencyClass residency = ResidencyClass::Spilled);
  int layer() const { return layer_; }
  ResidencyClass residency() const { return residency_; }

  static TensorStats compute_stats(const float* data, size_t count);
  static bool has_nonfinite(const TensorStats& stats);
  static double relative_l2_limit();
  static double max_abs_limit(ResidencyClass residency);

  LayerTapResult compare(const float* actual, const float* reference, size_t count,
                         ResidencyClass residency) const;
  LayerTapResult evaluate(const float* actual, const float* reference, size_t count) const;

  // Deterministic serialization + binary-safe text dump.
  std::string serialize(const LayerTapResult& result) const;
  bool write_dump(const std::string& path, const LayerTapResult& result,
                  std::string* err = nullptr) const;

  void set_eval_callback(t4x2_eval_callback_fn cb, void* user_data);
  bool invoke_eval_callback(int layer, const float* data, size_t count,
                            t4x2_layer_tap_result_t* out) const;

 private:
  int layer_ = -1;
  ResidencyClass residency_ = ResidencyClass::Spilled;
  t4x2_eval_callback_fn cb_ = nullptr;
  void* cb_user_data_ = nullptr;
};

}  // namespace t4x2
