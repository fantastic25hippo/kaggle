package qualify

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

// Go port of the verify_e2e.py laptop orchestrator: parse_args
// validation, bench case planning + interleaved A/B/A sweeps, engine
// plan-only launch resolution, and main()'s receipt assembly. The live
// path invokes the staged on-VM `kgrun-vm qualify-vm` (JSON config on
// stdin -> JSON receipt fragment on stdout; contract below) instead of
// spawning local llama-server daemons. verify_e2e.py stays until the
// live T4x2 A/B /completion parity gate passes.

// E2EOptions mirrors verify_e2e.parse_args fields.
type E2EOptions struct {
	Model, Mode, PhaseProfile string
	DryRun, AllowNoGPU        bool
	Backend, BackendA         string
	T4X2Engine, ModelPath     string
	OraclePath, OracleDir     string
	ObsDir, Out               string
	HardwareConfig            string
	CapVRAMMiB, RingMiB       int
	CtxSize                   int
	T4X2TPCache               int
	P2P                       string
	Repeats                   int
	PPLengths, TGTokens       []int
	DumpLayer, DumpLayerRef   string
	ActiveBytesGBPerToken     float64
	FlopsPerToken             float64
	Host                      string
	StartupTimeoutSec         float64
	TimeoutSec                float64
	BackendArgs               []string
	VMBinPath                 string // staged kgrun-vm for qualify-vm
	ConfigsDir                string // configs root (physics lookup)
	OracleDirs                []string
}

// DefaultE2EOptions mirrors parse_args defaults without hardcoding a model ID.
func DefaultE2EOptions() E2EOptions {
	return E2EOptions{
		Mode: "full", PhaseProfile: "phase3",
		RingMiB: 1280, T4X2TPCache: 1, P2P: "auto", Repeats: 3,
		PPLengths: []int{256, 1024}, TGTokens: []int{64, 256},
		Host: "127.0.0.1", StartupTimeoutSec: 900, TimeoutSec: 900,
		ConfigsDir: "configs",
	}
}

// ResolveDefaultModel reads default_model from <configsDir>/defaults.json.
func ResolveDefaultModel(configsDir string) (string, error) {
	if strings.TrimSpace(configsDir) == "" {
		configsDir = "configs"
	}
	p := filepath.Join(configsDir, "defaults.json")
	raw, err := os.ReadFile(p)
	if err != nil {
		return "", fmt.Errorf("read %s: %w", p, err)
	}
	var cfg struct {
		DefaultModel string `json:"default_model"`
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return "", fmt.Errorf("parse %s: %w", p, err)
	}
	m := strings.TrimSpace(cfg.DefaultModel)
	if m == "" {
		return "", fmt.Errorf("%s has empty default_model", p)
	}
	return m, nil
}

// Validate mirrors parse_args post-validation (fail messages verbatim).
func (o *E2EOptions) Validate() error {
	if o.Mode != "full" && o.Mode != "cap" {
		return fmt.Errorf("invalid choice: %q (choose from 'full', 'cap')", o.Mode)
	}
	if o.PhaseProfile != "phase2" && o.PhaseProfile != "phase3" {
		return fmt.Errorf("invalid choice: %q (choose from 'phase2', 'phase3')", o.PhaseProfile)
	}
	if o.Repeats < 3 {
		return fmt.Errorf("--repeats must be >= 3 for interleaved A/B/A (got %d)", o.Repeats)
	}
	if o.RingMiB <= 0 || o.RingMiB > 3072 {
		return fmt.Errorf("--ring-mib must be in 1..3072 (got %d)", o.RingMiB)
	}
	if o.CapVRAMMiB < 0 || o.CapVRAMMiB > 30720 {
		return fmt.Errorf("--cap-vram-mib invalid: %d", o.CapVRAMMiB)
	}
	if o.CtxSize != 0 && o.CtxSize < minDaemonCtxSize {
		return fmt.Errorf("--ctx-size must be >= %d (got %d)", minDaemonCtxSize, o.CtxSize)
	}
	if (o.PhaseProfile == "phase2" || o.PhaseProfile == "phase3") && o.T4X2TPCache != 1 {
		return fmt.Errorf("--phase-profile phase2|phase3 requires --t4x2-tp-cache 1 (never -sm layer for phase2/phase3)")
	}
	if o.P2P != "auto" && o.P2P != "on" && o.P2P != "off" {
		return fmt.Errorf("invalid choice: %q (choose from 'auto', 'on', 'off')", o.P2P)
	}
	if o.DryRun {
		o.AllowNoGPU = true
	}
	if o.BackendA == "" {
		o.BackendA = o.Backend
	}
	if o.ConfigsDir == "" {
		o.ConfigsDir = "configs"
	}
	return nil
}

// CandidateCapMiB mirrors candidate_cap_mib.
func CandidateCapMiB(o E2EOptions) int {
	if o.CapVRAMMiB != 0 {
		return o.CapVRAMMiB
	}
	if o.Mode == "cap" {
		return 20000
	}
	return 0
}

// InterleavedOrder mirrors interleaved_order (A,B,A per repeat).
func InterleavedOrder(repeats int) []string {
	var order []string
	for i := 0; i < repeats; i++ {
		order = append(order, "A", "B", "A")
	}
	return order
}

// BackendEnv mirrors backend_env: os environ + plan env + obs vars;
// tp-cache 1 unsets GGML_CUDA_DISABLE_GRAPHS (never =0) and pins
// T4X2_TP_CACHE=1.
func BackendEnv(tpCache int, launchEnv map[string]string, obsSubdir string) map[string]string {
	env := map[string]string{}
	for _, kv := range os.Environ() {
		if k, v, ok := strings.Cut(kv, "="); ok {
			env[k] = v
		}
	}
	for k, v := range launchEnv {
		env[k] = v
	}
	env["T4X2_OBS_DIR"] = obsSubdir
	env["T4X2_OBS_LEVEL"] = "step"
	if tpCache == 1 {
		delete(env, "GGML_CUDA_DISABLE_GRAPHS")
		env["T4X2_TP_CACHE"] = "1"
	}
	return env
}

const minDaemonCtxSize = 512

var daemonForbiddenFlags = []string{"-p", "--prompt", "-n", "--n-predict"}

// ValidateDaemonCmd mirrors BackendDaemon.start's refusal to pass CLI
// prompt/generation flags to the HTTP daemon and enforces a bounded
// -c / --ctx-size (>= 512) flag.
func ValidateDaemonCmd(cmd []string) error {
	for _, forbidden := range daemonForbiddenFlags {
		for _, a := range cmd {
			if a == forbidden {
				return fmt.Errorf("refusing to pass CLI %s to llama-server HTTP daemon", forbidden)
			}
		}
	}
	foundCtx := false
	for i := 0; i < len(cmd); i++ {
		a := cmd[i]
		var rawVal string
		switch {
		case a == "-c" || a == "--ctx-size":
			if i+1 >= len(cmd) {
				return fmt.Errorf("invalid %s flag: missing context size value", a)
			}
			i++
			rawVal = cmd[i]
		case strings.HasPrefix(a, "-c="):
			rawVal = strings.TrimPrefix(a, "-c=")
		case strings.HasPrefix(a, "--ctx-size="):
			rawVal = strings.TrimPrefix(a, "--ctx-size=")
		default:
			continue
		}
		n, err := strconv.Atoi(rawVal)
		if err != nil {
			return fmt.Errorf("invalid context size %q: must be an integer >= %d", rawVal, minDaemonCtxSize)
		}
		if n < minDaemonCtxSize {
			return fmt.Errorf("invalid context size %d: must be >= %d", n, minDaemonCtxSize)
		}
		foundCtx = true
	}
	if !foundCtx {
		return fmt.Errorf("refusing daemon launch without bounded -c/--ctx-size (>= %d)", minDaemonCtxSize)
	}
	return nil
}

// Launch mirrors engine_plan_launch's return dict.
type Launch struct {
	LaunchArgs       []string          `json:"launch_args"`
	Env              map[string]string `json:"env"`
	SplitMode        string            `json:"split_mode"`
	CtxSize          int               `json:"ctx_size,omitempty"`
	MoeCacheMiB      int               `json:"moe_cache_mib"`
	P2P              bool              `json:"p2p"`
	HasSpill         bool              `json:"has_spill"`
	SpilledRoutedGiB float64           `json:"spilled_routed_gib"`
	PinCapMiB        int               `json:"pin_cap_mib"`
	T4X2TPCache      int               `json:"t4x2_tp_cache"`
	VRAMGuardMiB     int               `json:"vram_guard_mib"`
	Capacity         map[string]any    `json:"capacity"`
	Source           string            `json:"source"`
}

func launchToMap(l *Launch) map[string]any {
	if l == nil {
		return map[string]any{}
	}
	raw, _ := json.Marshal(l)
	var m map[string]any
	_ = json.Unmarshal(raw, &m)
	if m == nil {
		m = map[string]any{}
	}
	return m
}

// LaunchHasSpill mirrors _launch_has_spill.
func LaunchHasSpill(l *Launch) bool {
	if l == nil {
		return false
	}
	if l.HasSpill {
		return true
	}
	// python: has_spill present wins; Go zero-value cannot distinguish
	// absent from false, so fall back to spilled_routed_gib only.
	return l.SpilledRoutedGiB > 1e-9
}

// EnginePlanLaunch mirrors engine_plan_launch (--plan-only probe).
func EnginePlanLaunch(o E2EOptions, oracle Oracle, obsDir string, capMiB *int) (*Launch, error) {
	if o.T4X2Engine == "" {
		return nil, fmt.Errorf("t4x2-engine --plan-only returned no plan")
	}
	if _, err := os.Stat(o.T4X2Engine); err != nil {
		return nil, fmt.Errorf("--t4x2-engine path does not exist: %s", o.T4X2Engine)
	}
	planObs := filepath.Join(obsDir, "plan_probe")
	if err := os.MkdirAll(planObs, 0o755); err != nil {
		return nil, err
	}
	arch := strVal(oracle.Data["architecture"])
	if arch == "" {
		arch = o.Model
	}
	timeout := o.TimeoutSec
	if timeout <= 0 {
		timeout = 900
	}
	cmd := []string{o.T4X2Engine, "--plan-only", "--model", arch,
		"--obs-dir", planObs, "--ring-mib", strconv.Itoa(o.RingMiB),
		"--t4x2-tp-cache", strconv.Itoa(o.T4X2TPCache),
		"--p2p", o.P2P, "--profile", "step", "--parity-oracle", oracle.Path}
	if o.ModelPath != "" {
		cmd = append(cmd, "--model-path", o.ModelPath)
	}
	effCap := o.CapVRAMMiB
	if capMiB != nil {
		effCap = *capMiB
	}
	if effCap != 0 {
		cmd = append(cmd, "--cap-vram-mib", strconv.Itoa(effCap))
	}
	if o.CtxSize > 0 {
		cmd = append(cmd, "--ctx-size", strconv.Itoa(o.CtxSize))
	}
	ctx, cancel := context.WithTimeout(context.Background(), time.Duration(timeout*float64(time.Second)))
	defer cancel()
	c := exec.CommandContext(ctx, cmd[0], cmd[1:]...)
	var stderr bytes.Buffer
	c.Stderr = &stderr
	if err := c.Run(); err != nil {
		code := -1
		if ee, ok := err.(*exec.ExitError); ok {
			code = ee.ExitCode()
		}
		return nil, fmt.Errorf("t4x2-engine --plan-only failed (%d): %s", code, strings.TrimSpace(stderr.String()))
	}
	raw, err := os.ReadFile(filepath.Join(planObs, "obs.jsonl"))
	if err != nil {
		return nil, fmt.Errorf("t4x2-engine --plan-only produced no memory_plan event")
	}
	var mem map[string]any
	for _, line := range strings.Split(string(raw), "\n") {
		var obj map[string]any
		if json.Unmarshal([]byte(line), &obj) != nil || obj == nil {
			continue
		}
		if obj["event"] == "memory_plan" {
			mem = obj
		}
	}
	if mem == nil {
		return nil, fmt.Errorf("t4x2-engine --plan-only produced no memory_plan event")
	}
	env := map[string]string{}
	for _, kv := range asList(mem["env"]) {
		s := strVal(kv)
		if k, v, ok := strings.Cut(s, "="); ok {
			env[k] = v
		}
	}
	spilled := FnumVal(mem["spilled_routed_gib"])
	if spilled == 0 {
		if capMap := asMap(mem["capacity"]); capMap != nil {
			spilled = FnumVal(capMap["spilled_routed_gib"])
		}
	}
	hasSpill := spilled > 1e-9
	if b, ok := mem["has_spill"].(bool); ok {
		hasSpill = b
	}
	var launchArgs []string
	for _, a := range asList(mem["launch_args"]) {
		launchArgs = append(launchArgs, pyStr(a))
	}
	capacity := asMap(mem["capacity"])
	if capacity == nil {
		capacity = map[string]any{}
	}
	splitMode := strVal(mem["split_mode"])
	if splitMode == "" {
		splitMode = "layer"
	}
	return &Launch{
		LaunchArgs: launchArgs, Env: env, SplitMode: splitMode,
		CtxSize:     int(FnumVal(mem["ctx_size"])),
		MoeCacheMiB: int(FnumVal(mem["moe_cache_mib"])),
		P2P:         pyTruthy(mem["p2p_matrix"]),
		HasSpill:    hasSpill, SpilledRoutedGiB: spilled,
		PinCapMiB:    int(FnumVal(mem["pin_cap_mib"])),
		T4X2TPCache:  int(FnumVal(mem["t4x2_tp_cache"])),
		VRAMGuardMiB: int(FnumVal(mem["vram_guard_mib"])),
		Capacity:     capacity, Source: "t4x2-engine",
	}, nil
}

// ResolveLaunch mirrors resolve_launch: plan-only is the single source
// of truth (no fallback launch); tp-cache 1 requires -sm tensor.
func ResolveLaunch(o E2EOptions, oracle Oracle, obsDir string, capMiB int) (*Launch, error) {
	if o.T4X2Engine == "" {
		return nil, fmt.Errorf("resolve_launch requires --t4x2-engine (plan-only is the single source of truth; fallback launch deleted)")
	}
	plan, err := EnginePlanLaunch(o, oracle, obsDir, &capMiB)
	if err != nil {
		return nil, err
	}
	modelRef := o.ModelPath
	if modelRef == "" {
		modelRef = strVal(oracle.Data["model_filename"])
		if modelRef == "" {
			modelRef = "model.gguf"
		}
	}
	if len(plan.LaunchArgs) < 2 || plan.LaunchArgs[0] != "-m" {
		plan.LaunchArgs = append([]string{"-m", modelRef}, plan.LaunchArgs...)
	} else {
		plan.LaunchArgs[1] = modelRef
	}
	if o.T4X2TPCache == 1 {
		la := plan.LaunchArgs
		hasTensor := false
		for i := 0; i+1 < len(la); i++ {
			if (la[i] == "-sm" || la[i] == "--split-mode") && la[i+1] == "tensor" {
				hasTensor = true
			}
		}
		if !hasTensor || plan.SplitMode != "tensor" {
			return nil, fmt.Errorf("--t4x2-tp-cache 1 requires -sm tensor (never -sm layer), got split_mode=%s launch_args=%v", pyRepr(plan.SplitMode), la)
		}
		for _, kv := range [][2]string{{"T4X2_TP_CACHE", "1"}, {"T4X2_RING_MIB", "256"}, {"T4X2_OBS_MOE", "1"}} {
			if plan.Env[kv[0]] != kv[1] {
				return nil, fmt.Errorf("--t4x2-tp-cache 1 requires plan env %s=%s, got %s", kv[0], kv[1], pyRepr(plan.Env[kv[0]]))
			}
		}
		guard := plan.Env["T4X2_TP_CACHE_GUARD_MIB"]
		_, guardErr := strconv.ParseUint(guard, 10, 64)
		if guard == "" || guardErr != nil {
			return nil, fmt.Errorf("--t4x2-tp-cache 1 requires plan env T4X2_TP_CACHE_GUARD_MIB=<9600|13887>, got %s", pyRepr(guard))
		}
		if _, present := plan.Env["GGML_CUDA_DISABLE_GRAPHS"]; present {
			return nil, fmt.Errorf("--t4x2-tp-cache 1 requires GGML_CUDA_DISABLE_GRAPHS unset in plan env")
		}
	}
	if err := ValidateDaemonCmd(plan.LaunchArgs); err != nil {
		return nil, fmt.Errorf("invalid engine launch_args: %w", err)
	}
	return plan, nil
}
