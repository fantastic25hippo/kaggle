package qualify

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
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
	ModelPath                 string
	OraclePath, OracleDir     string
	ObsDir, Out               string
	HardwareConfig            string
	CapVRAMMiB, RingMiB       int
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

var daemonForbiddenFlags = []string{"-p", "--prompt", "-n", "--n-predict"}

// ValidateDaemonCmd mirrors BackendDaemon.start's refusal to pass CLI
// prompt/generation flags to the HTTP daemon.
func ValidateDaemonCmd(cmd []string) error {
	for _, forbidden := range daemonForbiddenFlags {
		for _, a := range cmd {
			if a == forbidden {
				return fmt.Errorf("refusing to pass CLI %s to llama-server HTTP daemon", forbidden)
			}
		}
	}
	return nil
}

// Launch mirrors engine_plan_launch's return dict.
type Launch struct {
	LaunchArgs       []string          `json:"launch_args"`
	Env              map[string]string `json:"env"`
	SplitMode        string            `json:"split_mode"`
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

// guardMiBForCap computes the binding per-GPU VRAM guard from hardware config
// (configs/hardware/t4x2.json): 0 -> full safety ceiling (13887 MiB),
// 20000 -> Cap20 guard (9600 MiB), 19200..27200 -> min(full, ceil(cap/2)).
func guardMiBForCap(hwCfg map[string]any, capMiB int) (int, error) {
	fullGuard := int(FnumVal(hwCfg["safety_ceiling_mib"]))
	if fullGuard <= 0 {
		return 0, fmt.Errorf("hardware config missing valid safety_ceiling_mib")
	}
	cap20Guard := int(FnumVal(hwCfg["engine_cap20_guard_mib"]))
	if cap20Guard <= 0 {
		return 0, fmt.Errorf("hardware config missing valid engine_cap20_guard_mib")
	}
	if capMiB == 0 {
		return fullGuard, nil
	}
	if capMiB < 19200 || capMiB > 27200 {
		return 0, fmt.Errorf("invalid --cap-vram-mib: %d (must be 0 or in 19200..27200)", capMiB)
	}
	if capMiB == 20000 {
		return cap20Guard, nil
	}
	half := (capMiB + 1) / 2
	if half < fullGuard {
		return half, nil
	}
	return fullGuard, nil
}

// EnginePlanLaunch computes the deterministic llama-server launch plan in Go
// from configs/hardware/t4x2.json, E2EOptions, and Oracle metadata without
// spawning an external C++17 binary.
func EnginePlanLaunch(o E2EOptions, oracle Oracle, obsDir string, capMiB *int) (*Launch, error) {
	hwPath := o.HardwareConfig
	if hwPath == "" && o.ConfigsDir != "" {
		cand := filepath.Join(o.ConfigsDir, "hardware", "t4x2.json")
		if _, statErr := os.Stat(cand); statErr == nil {
			hwPath = cand
		}
	}
	hwCfg, err := LoadHardwareConfig(hwPath)
	if err != nil {
		return nil, err
	}
	ringMin := int(FnumVal(hwCfg["ring_min_mib"]))
	pinHardCap := int(FnumVal(hwCfg["pinned_hard_cap_mib"]))
	if ringMin > 0 && o.RingMiB < ringMin {
		return nil, fmt.Errorf("--ring-mib %d below hardware ring_min_mib %d", o.RingMiB, ringMin)
	}
	if pinHardCap > 0 && o.RingMiB > pinHardCap {
		return nil, fmt.Errorf("--ring-mib %d exceeds pinned_hard_cap_mib %d", o.RingMiB, pinHardCap)
	}
	effCap := o.CapVRAMMiB
	if capMiB != nil {
		effCap = *capMiB
	}
	guardMiB, err := guardMiBForCap(hwCfg, effCap)
	if err != nil {
		return nil, err
	}
	var effectiveP2P bool
	switch o.P2P {
	case "on":
		effectiveP2P = true
	case "off", "auto", "":
		effectiveP2P = false
	default:
		return nil, fmt.Errorf("invalid --p2p mode: %q (choose from 'auto', 'on', 'off')", o.P2P)
	}
	modelRef := o.ModelPath
	if modelRef == "" {
		modelRef = strVal(oracle.Data["model_filename"])
		if modelRef == "" {
			modelRef = "model.gguf"
		}
	}
	sm75Flags := []string{"-t", "4", "-fa", "on", "-ctk", "f16", "-ctv", "f16",
		"-ub", "1024", "-b", "2048", "-lv", "4"}
	var splitMode string
	var launchArgs []string
	env := map[string]string{
		"T4X2_OBS_DIR":   obsDir,
		"T4X2_OBS_LEVEL": "step",
	}
	if o.T4X2TPCache == 1 {
		// v1 TP=2 cache: tensor split in both Regime A (P2P) and Regime C (SHM NCCL).
		splitMode = "tensor"
		launchArgs = []string{
			"-m", modelRef, "-sm", "tensor", "-ngl", "99", "-ts", "1,1",
			"--t4x2-tp-cache", "1", "-ot", `token_embd\.weight=CPU`,
		}
		env["T4X2_TP_CACHE"] = "1"
		env["T4X2_TP_CACHE_GUARD_MIB"] = strconv.Itoa(guardMiB)
		env["T4X2_RING_MIB"] = "256"
		env["T4X2_OBS_MOE"] = "1"
	} else {
		if effectiveP2P {
			splitMode = "tensor"
		} else {
			splitMode = "layer"
		}
		launchArgs = []string{
			"-m", modelRef, "--split-mode", splitMode, "-ngl", "99", "-ts", "1,1",
		}
		env["T4X2_RING_MIB"] = strconv.Itoa(o.RingMiB)
		env["T4X2_TP_CACHE"] = "0"
	}
	launchArgs = append(launchArgs, sm75Flags...)
	if effCap > 0 {
		env["T4X2_VRAM_CAP_MIB"] = strconv.Itoa(effCap)
	}
	if effectiveP2P {
		env["NCCL_P2P_LEVEL"] = "SYS"
		env["NCCL_SHM_DISABLE"] = "1"
	}
	capacity := map[string]any{
		"cap_mode":          effCap != 0,
		"cap_vram_mib":      effCap,
		"ring_mib":          o.RingMiB,
		"guard_mib_per_gpu": guardMiB,
	}
	if ar := oracle.Data["ar_count"]; ar != nil {
		capacity["ar_count"] = ar
	}
	return &Launch{
		LaunchArgs:   launchArgs,
		Env:          env,
		SplitMode:    splitMode,
		MoeCacheMiB:  0,
		P2P:          effectiveP2P,
		HasSpill:     false,
		PinCapMiB:    0,
		T4X2TPCache:  o.T4X2TPCache,
		VRAMGuardMiB: guardMiB,
		Capacity:     capacity,
		Source:       "go-planner",
	}, nil
}

// ResolveLaunch computes the verified launch plan from configs/hardware/t4x2.json
// and enforces fail-closed invariants for t4x2_tp_cache=1 (-sm tensor, required env).
func ResolveLaunch(o E2EOptions, oracle Oracle, obsDir string, capMiB int) (*Launch, error) {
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
	return plan, nil
}
