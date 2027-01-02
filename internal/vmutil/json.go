// Package vmutil holds pure-stdlib JSON, numeric, log, VRAM, and nsys CSV
// parsers shared by both the host orchestrator (internal/qualify) and the
// static on-VM companion binary (cmd/kgrun-vm).
package vmutil

import (
	"encoding/json"
	"math"
	"strings"
)

// IsFinite reports whether f is neither NaN nor Inf.
func IsFinite(f float64) bool {
	return !math.IsNaN(f) && !math.IsInf(f, 0)
}

// FiniteFloat converts JSON-decoded numeric values (excluding bool) to a
// finite float64.
func FiniteFloat(v any) (float64, bool) {
	switch x := v.(type) {
	case json.Number:
		f, err := x.Float64()
		if err != nil || !IsFinite(f) {
			return 0, false
		}
		return f, true
	case float64:
		if !IsFinite(x) {
			return 0, false
		}
		return x, true
	case float32:
		f := float64(x)
		if !IsFinite(f) {
			return 0, false
		}
		return f, true
	case int:
		return float64(x), true
	case int64:
		return float64(x), true
	}
	return 0, false
}

// Fnum returns a pointer to the finite float64 value of v, or nil if v is
// non-numeric, boolean, or non-finite.
func Fnum(v any) *float64 {
	f, ok := FiniteFloat(v)
	if !ok {
		return nil
	}
	return &f
}

// Int64 converts an integral JSON-decoded number (excluding bool) to int64.
func Int64(v any) (int64, bool) {
	switch n := v.(type) {
	case float64:
		if IsFinite(n) && n == math.Trunc(n) {
			return int64(n), true
		}
	case float32:
		f := float64(n)
		if IsFinite(f) && f == math.Trunc(f) {
			return int64(f), true
		}
	case int:
		return int64(n), true
	case int64:
		return n, true
	case json.Number:
		if iv, err := n.Int64(); err == nil {
			return iv, true
		}
		if f, err := n.Float64(); err == nil && IsFinite(f) && f == math.Trunc(f) {
			return int64(f), true
		}
	}
	return 0, false
}

// FirstInt returns the first numeric value for keys in raw as an int64 pointer
// (truncating finite floats, excluding bools).
func FirstInt(raw map[string]any, keys ...string) *int64 {
	for _, key := range keys {
		v, ok := raw[key]
		if !ok {
			continue
		}
		if _, isBool := v.(bool); isBool {
			continue
		}
		if n, ok := v.(json.Number); ok {
			if iv, err := n.Int64(); err == nil {
				return &iv
			}
		}
		if f, ok := FiniteFloat(v); ok {
			iv := int64(f)
			return &iv
		}
	}
	return nil
}

// IntList extracts a slice of int64 from a JSON-decoded []any (non-integers map to 0).
func IntList(v any) []int64 {
	lst, ok := v.([]any)
	if !ok {
		return nil
	}
	out := make([]int64, 0, len(lst))
	for _, e := range lst {
		if n, ok := Int64(e); ok {
			out = append(out, n)
		} else {
			out = append(out, 0)
		}
	}
	return out
}

// FloatList extracts a slice of float64 from a JSON-decoded []any (non-finite map to 0).
func FloatList(v any) []float64 {
	lst, ok := v.([]any)
	if !ok {
		return nil
	}
	out := make([]float64, 0, len(lst))
	for _, e := range lst {
		if f, ok := FiniteFloat(e); ok {
			out = append(out, f)
		} else {
			out = append(out, 0)
		}
	}
	return out
}

// Str returns v as a string if it is one, otherwise "".
func Str(v any) string {
	if s, ok := v.(string); ok {
		return s
	}
	return ""
}

// DecodeObjectAt decodes the first JSON object starting at text[start:].
func DecodeObjectAt(text string, start int) map[string]any {
	if start < 0 || start >= len(text) {
		return nil
	}
	dec := json.NewDecoder(strings.NewReader(text[start:]))
	var obj map[string]any
	if err := dec.Decode(&obj); err != nil || obj == nil {
		return nil
	}
	return obj
}
