package qualifycore

import (
	"encoding/json"
	"os"
	"sort"
	"strings"
)

// LocalBarMiB is the post-teardown VRAM hard bar in MiB.
const LocalBarMiB = 256.0

// DecodeObjectAt decodes the first JSON object starting at text[start:]
// using a streaming decoder, returning nil on invalid bounds or decode error.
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

// MedianFloat64 returns the median of vals without mutating the input slice,
// or 0 when vals is empty.
func MedianFloat64(vals []float64) float64 {
	if len(vals) == 0 {
		return 0
	}
	sorted := append([]float64{}, vals...)
	sort.Float64s(sorted)
	mid := len(sorted) / 2
	if len(sorted)%2 == 1 {
		return sorted[mid]
	}
	return (sorted[mid-1] + sorted[mid]) / 2
}

// InterleavedOrder returns the A/B/A benchmark run sequence repeated repeats times.
func InterleavedOrder(repeats int) []string {
	var order []string
	for i := 0; i < repeats; i++ {
		order = append(order, "A", "B", "A")
	}
	return order
}

// BuildBackendEnv merges os.Environ(), launchEnv, and observation variables.
// When tpCache == 1, T4X2_TP_CACHE is set to "1" and GGML_CUDA_DISABLE_GRAPHS
// is stripped: if stripGraphsAfterLaunch is true it is deleted after merging
// launchEnv, otherwise it is stripped only from os.Environ() before merging
// launchEnv.
func BuildBackendEnv(tpCache int, launchEnv map[string]string, obsSubdir string, stripGraphsAfterLaunch bool) map[string]string {
	env := map[string]string{}
	for _, kv := range os.Environ() {
		if k, v, ok := strings.Cut(kv, "="); ok {
			if tpCache == 1 && !stripGraphsAfterLaunch && k == "GGML_CUDA_DISABLE_GRAPHS" {
				continue
			}
			env[k] = v
		}
	}
	for k, v := range launchEnv {
		env[k] = v
	}
	env["T4X2_OBS_DIR"] = obsSubdir
	env["T4X2_OBS_LEVEL"] = "step"
	if tpCache == 1 {
		if stripGraphsAfterLaunch {
			delete(env, "GGML_CUDA_DISABLE_GRAPHS")
		}
		env["T4X2_TP_CACHE"] = "1"
	}
	return env
}

// FormatEnv formats an environment map into sorted "K=V" entries for exec.Cmd.Env.
func FormatEnv(env map[string]string) []string {
	keys := make([]string, 0, len(env))
	for k := range env {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	out := make([]string, 0, len(keys))
	for _, k := range keys {
		out = append(out, k+"="+env[k])
	}
	return out
}

// HasSpill reports whether a launch plan involves CPU spillover. When explicit
// is non-nil, its value is returned directly; otherwise it falls back to
// spilledRoutedGiB > 1e-9.
func HasSpill(explicit *bool, spilledRoutedGiB float64) bool {
	if explicit != nil {
		return *explicit
	}
	return spilledRoutedGiB > 1e-9
}
