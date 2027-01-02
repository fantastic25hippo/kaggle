package qualify

import (
	"math"
	"time"
)

// KaggleWeeklyGPUHours is Kaggle's actual weekly GPU quota (30 GPU-hours/week),
// replacing the self-imposed 4-run / 2.5 GPU-hour session cap.
const KaggleWeeklyGPUHours = 30.0

// GPUBudget tracks per-run and cumulative weekly GPU-hour consumption against
// Kaggle's 30 GPU-hours/week quota so qualification stop decisions reflect real
// quota exhaustion.
type GPUBudget struct {
	WeeklyQuotaGPUHours     float64 `json:"weekly_quota_gpu_hours"`
	PriorConsumedGPUHours   float64 `json:"prior_consumed_gpu_hours"`
	RunGPUHours             float64 `json:"run_gpu_hours"`
	WeeklyConsumedGPUHours  float64 `json:"weekly_consumed_gpu_hours"`
	WeeklyRemainingGPUHours float64 `json:"weekly_remaining_gpu_hours"`
	QuotaExhausted          bool    `json:"quota_exhausted"`
	QuotaSource             string  `json:"quota_source"`
}

func round4(v float64) float64 {
	return math.Round(v*10000.0) / 10000.0
}

// ComputeRunGPUHours converts wall-clock session duration to consumed Kaggle
// GPU-hours (clamped at >= 0, rounded to 4 decimal places).
func ComputeRunGPUHours(wall time.Duration) float64 {
	if wall <= 0 {
		return 0.0
	}
	return round4(wall.Hours())
}

// EvaluateWeeklyBudget computes updated weekly GPU-hour consumption and
// exhaustion status against KaggleWeeklyGPUHours (30.0 GPU-hours/week).
func EvaluateWeeklyBudget(priorConsumed, runGPUHours float64) GPUBudget {
	if priorConsumed < 0 || math.IsNaN(priorConsumed) || math.IsInf(priorConsumed, 0) {
		priorConsumed = 0
	}
	if runGPUHours < 0 || math.IsNaN(runGPUHours) || math.IsInf(runGPUHours, 0) {
		runGPUHours = 0
	}
	consumed := round4(priorConsumed + runGPUHours)
	remaining := round4(KaggleWeeklyGPUHours - consumed)
	if remaining < 0 {
		remaining = 0
	}
	return GPUBudget{
		WeeklyQuotaGPUHours:     KaggleWeeklyGPUHours,
		PriorConsumedGPUHours:   round4(priorConsumed),
		RunGPUHours:             round4(runGPUHours),
		WeeklyConsumedGPUHours:  consumed,
		WeeklyRemainingGPUHours: remaining,
		QuotaExhausted:          consumed >= KaggleWeeklyGPUHours,
		QuotaSource:             "kaggle_weekly_30h",
	}
}

// AttachGPUBudget records gpu_budget metadata on a qualification receipt map.
func AttachGPUBudget(receipt map[string]any, priorConsumed, runGPUHours float64) GPUBudget {
	b := EvaluateWeeklyBudget(priorConsumed, runGPUHours)
	receipt["gpu_budget"] = map[string]any{
		"weekly_quota_gpu_hours":     b.WeeklyQuotaGPUHours,
		"prior_consumed_gpu_hours":   b.PriorConsumedGPUHours,
		"run_gpu_hours":              b.RunGPUHours,
		"weekly_consumed_gpu_hours":  b.WeeklyConsumedGPUHours,
		"weekly_remaining_gpu_hours": b.WeeklyRemainingGPUHours,
		"quota_exhausted":            b.QuotaExhausted,
		"quota_source":               b.QuotaSource,
	}
	return b
}
