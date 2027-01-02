package qualify

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/vmutil"
)

// Hardware config loading, throughput bars, and the 9-clause
// EvaluateReceiptOK predicate (fail-closed, exact semantics).

const (
	FullMaxAbsLogP = 0.02
	CapMaxAbsLogP  = 0.10
)

var PhaseProfiles = []string{"phase2", "phase3"}

// DefaultHardwareConfigPath finds configs/hardware/t4x2.json by walking up
// from the working directory.
func DefaultHardwareConfigPath() (string, error) {
	dir, err := os.Getwd()
	if err != nil {
		return "", err
	}
	for {
		p := filepath.Join(dir, "configs", "hardware", "t4x2.json")
		if _, err := os.Stat(p); err == nil {
			return p, nil
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return "", fmt.Errorf("cannot read hardware config configs/hardware/t4x2.json: not found from %s", dir)
		}
		dir = parent
	}
}

// LoadHardware loads a typed config.Hardware from path (defaulting to
// configs/hardware/t4x2.json when path is empty).
func LoadHardware(path string) (config.Hardware, error) {
	p := path
	if p == "" {
		var err error
		p, err = DefaultHardwareConfigPath()
		if err != nil {
			return config.Hardware{}, err
		}
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		return config.Hardware{}, fmt.Errorf("cannot read hardware config %s: %w", p, err)
	}
	var hw config.Hardware
	if err := json.Unmarshal(raw, &hw); err != nil {
		return config.Hardware{}, fmt.Errorf("cannot read hardware config %s: %w", p, err)
	}
	return hw, nil
}

// LoadHardwareConfig loads the hardware config as a map (for legacy predicate
// callers), deriving safety_ceiling_mib = vram_per_gpu_mib - vram_safety_headroom_mib
// via config.Hardware when safety_ceiling_mib is absent.
func LoadHardwareConfig(path string) (map[string]any, error) {
	p := path
	if p == "" {
		var err error
		p, err = DefaultHardwareConfigPath()
		if err != nil {
			return nil, err
		}
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		return nil, fmt.Errorf("cannot read hardware config %s: %w", p, err)
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var cfg any
	if err := dec.Decode(&cfg); err != nil {
		return nil, fmt.Errorf("cannot read hardware config %s: %w", p, err)
	}
	m, ok := cfg.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("hardware config %s is not a JSON object", p)
	}
	out := make(map[string]any, len(m)+1)
	for k, v := range m {
		out[k] = v
	}
	if _, hasCeiling := out["safety_ceiling_mib"]; !hasCeiling {
		var hw config.Hardware
		if err := json.Unmarshal(raw, &hw); err == nil && hw.VRAMPerGPUMiB > 0 && hw.VRAMSafetyHeadroomMiB >= 0 {
			if _, hasPer := out["vram_per_gpu_mib"]; hasPer {
				if _, hasHead := out["vram_safety_headroom_mib"]; hasHead {
					out["safety_ceiling_mib"] = float64(hw.SafetyCeilingMiB())
				}
			}
		} else {
			per := Fnum(out["vram_per_gpu_mib"])
			head := Fnum(out["vram_safety_headroom_mib"])
			if per != nil && head != nil {
				out["safety_ceiling_mib"] = *per - *head
			}
		}
	}
	return out, nil
}

// Fnum parses finite JSON/Go numeric values via vmutil.Fnum (bools excluded).
func Fnum(v any) *float64 {
	return vmutil.Fnum(v)
}

func isFinite(f float64) bool { return !math.IsNaN(f) && !math.IsInf(f, 0) }

func fnumEq(v any, want float64) bool {
	f := Fnum(v)
	return f != nil && *f == want
}

func isNum(v any) bool { return Fnum(v) != nil }

func isNonEmpty(v any) bool {
	switch x := v.(type) {
	case nil:
		return false
	case bool:
		return x
	case string:
		return x != ""
	case []any:
		return len(x) > 0
	case map[string]any:
		return len(x) > 0
	default:
		if f := Fnum(v); f != nil {
			return *f != 0
		}
		return true
	}
}

func asBool(v any) bool {
	switch x := v.(type) {
	case nil:
		return false
	case bool:
		return x
	case string:
		return x != ""
	default:
		if f := Fnum(v); f != nil {
			return *f != 0
		}
		return false
	}
}

func tokensEqual(a, b any) bool {
	if fa, fb := Fnum(a), Fnum(b); fa != nil && fb != nil {
		return *fa == *fb
	}
	return a == b
}

func fmtVal(v any) string {
	if v == nil {
		return "<nil>"
	}
	return fmt.Sprintf("%v", v)
}

func deepGet(m any, path ...string) any {
	cur := m
	for _, k := range path {
		mp, ok := cur.(map[string]any)
		if !ok {
			return nil
		}
		v, ok := mp[k]
		if !ok {
			return nil
		}
		cur = v
	}
	return cur
}

// pick returns the first path whose deep-get value is non-nil.
func pick(rec map[string]any, paths ...[]string) any {
	for _, p := range paths {
		if v := deepGet(rec, p...); v != nil {
			return v
		}
	}
	return nil
}

// orPick returns the first non-empty value in vals.
func orPick(vals ...any) any {
	for _, v := range vals {
		if isNonEmpty(v) {
			return v
		}
	}
	return nil
}

func asMap(v any) map[string]any {
	if m, ok := v.(map[string]any); ok {
		return m
	}
	return map[string]any{}
}

func asList(v any) []any {
	if l, ok := v.([]any); ok {
		return l
	}
	return nil
}

// gpuList extracts a per-GPU float64 slice from a numeric list or int-keyed map.
func gpuList(v any) []float64 {
	switch x := v.(type) {
	case []float64:
		if len(x) == 0 {
			return nil
		}
		out := make([]float64, len(x))
		for i, f := range x {
			if !isFinite(f) {
				return nil
			}
			out[i] = f
		}
		return out
	case []any:
		if len(x) == 0 {
			return nil
		}
		out := make([]float64, len(x))
		for i, e := range x {
			f := Fnum(e)
			if f == nil {
				return nil
			}
			out[i] = *f
		}
		return out
	case map[string]any:
		if len(x) == 0 {
			return nil
		}
		type kv struct {
			k int64
			v float64
		}
		items := make([]kv, 0, len(x))
		for ks, val := range x {
			n, err := strconv.ParseInt(strings.TrimSpace(ks), 10, 64)
			if err != nil {
				return nil
			}
			f := Fnum(val)
			if f == nil {
				return nil
			}
			items = append(items, kv{n, *f})
		}
		sort.Slice(items, func(i, j int) bool { return items[i].k < items[j].k })
		out := make([]float64, len(items))
		for i, it := range items {
			out[i] = it.v
		}
		return out
	}
	return nil
}

// ThroughputBars holds the Regime C / p2p matrix throughput bars.
type ThroughputBars struct {
	DecodeTokS float64  `json:"decode_tok_s"`
	PP256TokS  *float64 `json:"pp256_tok_s"`
	PP1024TokS float64  `json:"pp1024_tok_s"`
}

func fptr(f float64) *float64 { return &f }

func ThroughputBarsFor(phaseProfile string, p2pMatrix any, arCount *int64, mode string) (ThroughputBars, error) {
	if phaseProfile != "phase2" && phaseProfile != "phase3" {
		return ThroughputBars{}, fmt.Errorf("phase_profile must be one of ('phase2', 'phase3'), got %q", phaseProfile)
	}
	if mode != "full" && mode != "cap" {
		return ThroughputBars{}, fmt.Errorf("mode must be 'full' or 'cap', got %q", mode)
	}
	phase3 := phaseProfile == "phase3"
	if asBool(p2pMatrix) {
		b := ThroughputBars{PP1024TokS: 650.0}
		if mode == "full" {
			b.DecodeTokS = 80.0
		} else {
			b.DecodeTokS = 60.0
		}
		if phase3 {
			b.PP256TokS = fptr(350.0)
			b.PP1024TokS = 750.0
		}
		return b, nil
	}
	var decode float64
	if mode == "full" {
		if arCount == nil {
			return ThroughputBars{}, fmt.Errorf("Regime C full decode bar requires ar_count")
		}
		decode = math.Floor(80 * 12.5 / (12.5 + float64(*arCount)*0.02618))
	} else {
		decode = 55.0
	}
	b := ThroughputBars{DecodeTokS: decode, PP1024TokS: 650.0}
	if phase3 {
		b.PP256TokS = fptr(340.0)
		b.PP1024TokS = 700.0
	}
	return b, nil
}

// ClauseNames lists the 9 qualification clauses in evaluation order.
var ClauseNames = []string{
	"clause1_parity", "clause2_zero_post_boot_io", "clause3_cgroup_safety",
	"clause4_vram_ledger", "clause5_pinned_ceiling", "clause6_teardown",
	"clause7_graph_sync", "clause8_counters", "clause9_throughput",
}

// EvaluateReceiptOK evaluates all 9 qualification clauses fail-closed, mutates
// receipt with clause_results / failure_reasons / ok, and returns the verdict.
func EvaluateReceiptOK(receipt map[string]any, hwCfg map[string]any, phaseProfile string) (bool, error) {
	res, err := EvaluateReceipt(receipt, hwCfg, phaseProfile)
	if err != nil {
		return false, err
	}
	receipt["clause_results"] = res.ClauseResults
	receipt["failure_reasons"] = res.FailureReasons
	receipt["ok"] = res.OK
	return res.OK, nil
}

// EvaluateReceipt evaluates all 9 qualification clauses fail-closed and returns
// a typed ClauseEvalResult without mutating receipt.
func EvaluateReceipt(receipt map[string]any, hwCfg map[string]any, phaseProfile string) (ClauseEvalResult, error) {
	if phaseProfile != "phase2" && phaseProfile != "phase3" {
		return ClauseEvalResult{}, fmt.Errorf("phase_profile must be one of ('phase2', 'phase3'), got %q", phaseProfile)
	}
	hw := hwCfg
	if hw == nil {
		hw = map[string]any{}
	}
	modeVal := orPick(receipt["mode"], deepGet(receipt, "parity", "mode"))
	if modeVal == nil {
		modeVal = "full"
	}
	isFull := modeVal == "full"
	results := map[string]bool{}
	var reasons []string
	clause := func(name string, ok bool, reason string) {
		results[name] = ok
		if !ok {
			reasons = append(reasons, reason)
		}
	}

	// Clause 1: governing parity.
	c1OK, c1Reason := clause1Parity(receipt, isFull)
	clause("clause1_parity", c1OK, c1Reason)

	// Clause 2: zero post-boot GGUF/GCSFuse I/O.
	fdClosed := pick(receipt, []string{"gguf_fd_closed"}, []string{"moe_telemetry", "gguf_fd_closed"}, []string{"telemetry", "gguf_fd_closed"}, []string{"gguf", "fd_closed"})
	postBytes := pick(receipt, []string{"gguf_post_boot_read_bytes"}, []string{"moe_telemetry", "gguf_post_boot_read_bytes"}, []string{"telemetry", "gguf_post_boot_read_bytes"}, []string{"gguf", "post_boot_read_bytes"})
	rchar := pick(receipt, []string{"rchar_delta"}, []string{"gguf", "rchar_delta"}, []string{"telemetry", "rchar_delta"})
	c2OK := fdClosed == true && fnumEq(postBytes, 0.0) && fnumEq(rchar, 0.0)
	clause("clause2_zero_post_boot_io", c2OK, fmt.Sprintf("clause2 zero post-boot GGUF IO: gguf_fd_closed=%v gguf_post_boot_read_bytes=%v rchar_delta=%v (need true/0/0)", fdClosed, postBytes, rchar))

	// Clause 3: cgroup safety.
	c3OK, c3Reason := clause3Cgroup(receipt, hw)
	clause("clause3_cgroup_safety", c3OK, c3Reason)

	// Clause 4: VRAM & ledger closure.
	c4OK, c4Reason := clause4VRAM(receipt, hw, isFull)
	if c4Reason == "" && !c4OK {
		c4Reason = "clause4 VRAM & ledger closure FAILED"
	}
	clause("clause4_vram_ledger", c4OK, c4Reason)

	// Clause 5: pinned ceiling.
	pinned := pick(receipt, []string{"pinned_mib"}, []string{"moe_telemetry", "pinned_mib"}, []string{"telemetry", "pinned_mib"})
	hardCap := Fnum(hw["pinned_hard_cap_mib"])
	pinnedF := Fnum(pinned)
	c5OK := pinnedF != nil && *pinnedF <= 512.0 && hardCap != nil && *pinnedF <= *hardCap
	clause("clause5_pinned_ceiling", c5OK, fmt.Sprintf("clause5 pinned ceiling: pinned_mib=%s (need <=512 and <= pinned_hard_cap_mib=%s)", fmtVal(pinnedFVal(pinnedF)), fmtVal(hardCapVal(hardCap))))

	// Clause 6: teardown.
	clause("clause6_teardown", clause6Teardown(receipt), fmt.Sprintf("clause6 teardown: teardown_vram_mib=%v (need [0, 0])", teardownVal(receipt)))

	// Clause 7: graph & sync discipline.
	c7OK, c7Reason := clause7GraphSync(receipt)
	clause("clause7_graph_sync", c7OK, c7Reason)

	// Clause 8: counters.
	c8OK, c8Reason := clause8Counters(receipt)
	clause("clause8_counters", c8OK, c8Reason)

	// Clause 9: throughput bars.
	c9OK, c9Reason := clause9Throughput(receipt, hw, phaseProfile, modeVal)
	clause("clause9_throughput", c9OK, c9Reason)

	if reasons == nil {
		reasons = []string{}
	}
	return ClauseEvalResult{
		OK:             len(reasons) == 0,
		ClauseResults:  results,
		FailureReasons: reasons,
	}, nil
}

func pinnedFVal(f *float64) any {
	if f == nil {
		return nil
	}
	return *f
}
func hardCapVal(f *float64) any { return pinnedFVal(f) }
