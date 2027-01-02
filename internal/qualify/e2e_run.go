package qualify

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/shellquote"
)

// Laptop orchestrator (verify_e2e.main receipt assembly) driving the
// staged on-VM qualify-vm; split from e2e.go (<=500-line rule).

// QualifyVMRequest is the JSON config sent on stdin to the staged
// on-VM `kgrun-vm qualify-vm`. The VM runner answers on stdout with a
// JSON receipt fragment: {parity, benchmark, throughput, moe (raw
// T4X2_OBS_MOE objects), dump_layer records or dump_layers,
// cgroup{oom_kill,anon,file,memory_peak}, vram_peak_mib, ledger_mib,
// pinned_mib, teardown_vram_mib, meta_split1_syncs,
// host_call_overhead_pct, host_call_us_per_layer, counters_wired,
// moe_telemetry{sync_counter,graph_recapture_count,
// spilled_expert_cpu_fallback_count,hot_eviction_on_miss_count,
// exposed_h2d_ms,exposed_h2d_ms_present,gguf_fd_closed,
// gguf_post_boot_read_bytes}, gguf_fd_closed,
// gguf_post_boot_read_bytes, rchar_delta, nvidia_smi, ps,
// nsys_residual_pct?}. The laptop side evaluates the 9-clause gate.
// Backend/BackendA carry the llama-server binary paths (A per
// --backend-a/default, B per --backend): plan-only launch maps have
// no binary field, so the VM resolves each daemon's executable from
// launch_<x>.binary if set, else backend_a (A) / backend (B). The VM
// also accepts a direct single-shot config ({base_url,prompt,...})
// and a backends[] lifecycle config on the same stdin channel; the
// presence of launch_a/launch_b or prompts selects fragment mode.
type QualifyVMRequest struct {
	Model        string         `json:"model"`
	Mode         string         `json:"mode"`
	PhaseProfile string         `json:"phase_profile"`
	BaselineKey  string         `json:"baseline_key"`
	Backend      string         `json:"backend,omitempty"`
	BackendA     string         `json:"backend_a,omitempty"`
	Prompts      []any          `json:"prompts"`
	PPLengths    []int          `json:"pp_lengths"`
	TGTokens     []int          `json:"tg_tokens"`
	Repeats      int            `json:"repeats"`
	RingMiB      int            `json:"ring_mib"`
	T4X2TPCache  int            `json:"t4x2_tp_cache"`
	P2P          string         `json:"p2p"`
	CapVRAMMiB   int            `json:"cap_vram_mib"`
	LaunchA      map[string]any `json:"launch_a"`
	LaunchB      map[string]any `json:"launch_b"`
}

// QualifyVMRunner executes qualify-vm (injected in tests).
type QualifyVMRunner func(ctx context.Context, req QualifyVMRequest) (map[string]any, error)

// ExecQualifyVMRunner runs the staged kgrun-vm binary either over JWS
// (when jc != nil && kernelID != "", discovering /tmp/kgrun/bin/kgrun-vm-*
// if vmBin is empty and failing closed if unstaged) or locally via
// exec.CommandContext (for local invocations and tests).
func ExecQualifyVMRunner(ctx context.Context, jc *jws.Client, kernelID, vmBin string, req QualifyVMRequest) (map[string]any, error) {
	raw, err := json.Marshal(req)
	if err != nil {
		return nil, err
	}
	if jc != nil && kernelID != "" {
		return execQualifyVMOverJWS(ctx, jc, kernelID, vmBin, raw)
	}
	bin := vmBin
	if bin == "" {
		bin = os.Getenv("KGRUN_VM_BIN")
	}
	if bin == "" {
		bin = "kgrun-vm"
	}
	c := exec.CommandContext(ctx, bin, "qualify-vm")
	c.Stdin = bytes.NewReader(raw)
	var stdout, stderr bytes.Buffer
	c.Stdout = &stdout
	c.Stderr = &stderr
	if err := c.Run(); err != nil {
		code := -1
		if ee, ok := err.(*exec.ExitError); ok {
			code = ee.ExitCode()
		}
		return nil, fmt.Errorf("kgrun-vm qualify-vm exited %d: %s", code, strings.TrimSpace(stderr.String()))
	}
	return parseQualifyVMStdout(stdout.String())
}

func execQualifyVMOverJWS(ctx context.Context, jc *jws.Client, kernelID, vmBin string, reqJSON []byte) (map[string]any, error) {
	b64 := base64.StdEncoding.EncodeToString(reqJSON)
	var vmResolve string
	if strings.TrimSpace(vmBin) != "" {
		vmResolve = fmt.Sprintf("VM=%s; [ -x \"$VM\" ] || { echo 'kgrun-vm not staged on VM' >&2; exit 127; }", shellquote.Quote(vmBin))
	} else {
		vmResolve = "VM=$(ls -t /tmp/kgrun/bin/kgrun-vm-* 2>/dev/null | head -n1); [ -n \"$VM\" ] && [ -x \"$VM\" ] || { echo 'kgrun-vm not staged on VM' >&2; exit 127; }"
	}
	cmd := fmt.Sprintf("%s; printf '%%s' %s | base64 -d | \"$VM\" qualify-vm", vmResolve, shellquote.Quote(b64))
	res, err := jc.ExecShell(ctx, kernelID, cmd, 15*time.Minute)
	if err != nil {
		return nil, fmt.Errorf("jws kgrun-vm qualify-vm: %w", err)
	}
	if res == nil {
		return nil, fmt.Errorf("kgrun-vm qualify-vm failed over JWS: nil result")
	}
	if res.TimedOut {
		return nil, fmt.Errorf("kgrun-vm qualify-vm timed out over JWS: %s", strings.TrimSpace(res.Stderr))
	}
	if res.ExitCode != 0 {
		return nil, fmt.Errorf("kgrun-vm qualify-vm failed over JWS (exit=%d): %s", res.ExitCode, strings.TrimSpace(res.Stderr))
	}
	return parseQualifyVMStdout(res.Stdout)
}

func parseQualifyVMStdout(out string) (map[string]any, error) {
	text := strings.TrimSpace(out)
	var frag map[string]any
	if err := json.Unmarshal([]byte(text), &frag); err == nil && frag != nil {
		return frag, nil
	}
	if obj := DecodeObjectAt(text, strings.LastIndex(text, "{")); obj != nil {
		return obj, nil
	}
	return nil, fmt.Errorf("kgrun-vm qualify-vm: no JSON object on stdout")
}

func hwSubset(hw map[string]any) map[string]any {
	out := map[string]any{}
	for _, k := range []string{"vram_per_gpu_mib", "vram_safety_headroom_mib", "safety_ceiling_mib",
		"engine_cap20_guard_mib", "ring_min_mib", "pinned_hard_cap_mib",
		"host_ram_ceiling_mib", "host_ram_headroom_mib"} {
		out[k] = hw[k]
	}
	return out
}

func receiptConfig(o E2EOptions, candCap int, launchA, launchB map[string]any) map[string]any {
	return map[string]any{
		"backend": o.Backend, "backend_a": o.BackendA, "model_path": o.ModelPath,
		"ring_mib": o.RingMiB, "t4x2_tp_cache": o.T4X2TPCache,
		"cap_vram_mib_a": 0, "cap_vram_mib_b": candCap, "p2p": o.P2P,
		"repeats": o.Repeats, "pp_lengths": o.PPLengths, "tg_tokens": o.TGTokens,
		"dump_layer": o.DumpLayer, "dump_layer_ref": o.DumpLayerRef,
		"launch_a": launchA, "launch_b": launchB,
	}
}

// RunE2E mirrors verify_e2e.main's receipt assembly for --dry-run and
// the qualify-vm live path. Returns (receipt, exitCode, error);
// validation/config failures return exitCode 2 (python fail()).
func RunE2E(ctx context.Context, o E2EOptions, vm QualifyVMRunner) (map[string]any, int, error) {
	if err := o.Validate(); err != nil {
		return nil, 2, err
	}
	if strings.TrimSpace(o.Model) == "" {
		m, err := ResolveDefaultModel(o.ConfigsDir)
		if err != nil {
			return nil, 2, fmt.Errorf("--model is required (or set default_model in configs/defaults.json): %w", err)
		}
		o.Model = m
	}
	hwPath := o.HardwareConfig
	if hwPath == "" && o.ConfigsDir != "" {
		cand := filepath.Join(o.ConfigsDir, "hardware", "t4x2.json")
		if _, statErr := os.Stat(cand); statErr == nil {
			hwPath = cand
		}
	}
	hw, err := LoadHardware(hwPath)
	if err != nil {
		return nil, 2, err
	}
	hwCfg, err := LoadHardwareConfig(hwPath)
	if err != nil {
		return nil, 2, err
	}
	if hw.RingMinMiB > 0 && o.RingMiB < hw.RingMinMiB {
		return nil, 2, fmt.Errorf("--ring-mib %d below hardware ring_min_mib %d", o.RingMiB, hw.RingMinMiB)
	}
	if hw.PinnedHardCapMiB > 0 && o.RingMiB > hw.PinnedHardCapMiB {
		return nil, 2, fmt.Errorf("--ring-mib %d exceeds pinned_hard_cap_mib %d", o.RingMiB, hw.PinnedHardCapMiB)
	}
	dirs := o.OracleDirs
	if len(dirs) == 0 {
		dirs = []string{filepath.Join("t4x2-kaggle-engine", "oracles"), "oracles"}
		if o.ConfigsDir != "" {
			if absCfg, aerr := filepath.Abs(o.ConfigsDir); aerr == nil {
				dirs = append(dirs, filepath.Join(filepath.Dir(absCfg), "t4x2-kaggle-engine", "oracles"))
			}
		}
	}
	oracle, err := FindOracle(o.Model, o.OraclePath, o.OracleDir, dirs)
	if err != nil {
		return nil, 2, err
	}
	baselineKey, baseline, err := PickBaseline(oracle, o.Mode)
	if err != nil {
		return nil, 2, err
	}
	obsDir := o.ObsDir
	if obsDir == "" {
		obsDir, _ = os.MkdirTemp("", "t4x2_verify_e2e_")
	}
	if err := os.MkdirAll(obsDir, 0o755); err != nil {
		return nil, 2, err
	}
	outPath := o.Out
	if outPath == "" {
		outPath = filepath.Join(obsDir, "receipt.json")
	}
	candCap := CandidateCapMiB(o)
	modelsDir := filepath.Join(o.ConfigsDir, "models")
	physics := LoadModelPhysics(o.ActiveBytesGBPerToken, o.FlopsPerToken, o.Model, oracle.Data, modelsDir)
	var launchA, launchB *Launch
	if o.T4X2Engine != "" {
		if launchA, err = ResolveLaunch(o, oracle, obsDir, 0); err != nil {
			return nil, 2, err
		}
		if launchB, err = ResolveLaunch(o, oracle, obsDir, candCap); err != nil {
			return nil, 2, err
		}
	}
	p2pMatrix := false
	var arCount any
	if launchB != nil {
		p2pMatrix = launchB.P2P
		if v := launchB.Capacity["ar_count"]; v != nil {
			arCount = v
		} else if v := launchB.Capacity["allreduce_count"]; v != nil {
			arCount = v
		}
	}
	if arCount == nil {
		arCount = oracle.Data["ar_count"]
	}
	receipt := map[string]any{
		"schema": "t4x2_verify_e2e_receipt_v1", "model": o.Model,
		"architecture": oracle.Data["architecture"], "oracle_path": oracle.Path,
		"oracle_model": oracle.Data["model"], "oracle_sha256": oracle.Data["model_sha256"],
		"mode": o.Mode, "phase_profile": o.PhaseProfile,
		"hardware_config": hwSubset(hwCfg), "p2p_matrix": p2pMatrix, "ar_count": arCount,
		"baseline_key": baselineKey, "dry_run": o.DryRun,
		"config":        receiptConfig(o, candCap, launchToMap(launchA), launchToMap(launchB)),
		"model_physics": physics, "roofline_constants": RooflineConstants(hw),
		"checks": map[string]any{}, "failures": []any{},
	}
	if o.DryRun {
		dumpCheck := CollectLayerDumps(o.DumpLayer, o.DumpLayerRef, o.Mode, obsDir, nil)
		if o.DumpLayer != "" && dumpCheck["pass"] != true {
			for _, f := range dumpCheck["failures"].([]string) {
				receipt["failures"] = append(receipt["failures"].([]any), f)
			}
		}
		receipt["dump_layer"] = dumpCheck
		stepPath, werr := WriteStepProfiles(obsDir, nil)
		if werr != nil {
			return nil, 1, werr
		}
		receipt["step_profiles"] = map[string]any{
			"path": stepPath, "count": 0, "written": true, "records": []any{},
		}
		receipt["roofline"] = map[string]any{
			"constants": RooflineConstants(hw), "model_physics": physics, "phase_metrics": map[string]any{},
		}
		receipt["checks"] = map[string]any{
			"dry_run": true, "oracle_loaded": true, "launch_resolved": launchA != nil,
			"dump_layer": dumpCheck["pass"], "step_profiles_written": true,
		}
		receipt["receipt_path"] = outPath
		if _, err := EvaluateReceiptOK(receipt, hwCfg, o.PhaseProfile); err != nil {
			return receipt, 1, err
		}
		if err := WriteReceipt(outPath, receipt); err != nil {
			return receipt, 1, err
		}
		if receipt["ok"] == true {
			return receipt, 0, nil
		}
		return receipt, 1, nil
	}
	if vm == nil {
		vm = func(ctx context.Context, req QualifyVMRequest) (map[string]any, error) {
			return ExecQualifyVMRunner(ctx, o.JWS, o.KernelID, o.VMBinPath, req)
		}
	}
	req := QualifyVMRequest{
		Model: o.Model, Mode: o.Mode, PhaseProfile: o.PhaseProfile,
		BaselineKey: baselineKey, Backend: o.Backend, BackendA: o.BackendA,
		Prompts:   asList(baseline["prompts"]),
		PPLengths: o.PPLengths, TGTokens: o.TGTokens, Repeats: o.Repeats,
		RingMiB: o.RingMiB, T4X2TPCache: o.T4X2TPCache, P2P: o.P2P,
		CapVRAMMiB: candCap, LaunchA: launchToMap(launchA), LaunchB: launchToMap(launchB),
	}
	frag, err := vm(ctx, req)
	if err != nil {
		return receipt, 1, err
	}
	mergeReceiptFragment(receipt, frag, o, hw, obsDir, physics, outPath, baseline)
	if _, err := EvaluateReceiptOK(receipt, hwCfg, o.PhaseProfile); err != nil {
		return receipt, 1, err
	}
	if receipt["ok"] != true {
		if _, aerr := AppendImpossibleEntry(filepath.Join(obsDir, "IMPOSSIBLE.md"), receipt, DiagnoseFailure(receipt), "", ""); aerr != nil {
			return receipt, 1, aerr
		}
	}
	if err := WriteReceipt(outPath, receipt); err != nil {
		return receipt, 1, err
	}
	if receipt["ok"] == true {
		return receipt, 0, nil
	}
	return receipt, 1, nil
}

func mergeReceiptFragment(receipt, frag map[string]any, o E2EOptions, hw config.Hardware, obsDir string, physics map[string]any, outPath string, baseline map[string]any) {
	parity := asMap(frag["parity"])
	if parity == nil {
		parity = map[string]any{"mode": o.Mode, "max_abs_limit": FnumVal(map[string]any{"x": FullMaxAbsLogP}), "prompts": []any{}, "pass": false, "failures": []any{"not run"}}
		if o.Mode != "full" {
			parity["max_abs_limit"] = CapMaxAbsLogP
		}
	}
	bench := asMap(frag["benchmark"])
	if bench == nil {
		bench = map[string]any{"order": InterleavedOrder(o.Repeats), "repeats": o.Repeats, "cases": map[string]any{}, "pp": map[string]any{}, "tg": map[string]any{}, "pass": false, "failures": []any{"not run"}}
	}
	receipt["parity"] = parity
	receipt["benchmark"] = bench
	// Step profiles from raw MOE lines + bench phase medians.
	var moeLines []map[string]any
	for _, m := range asList(frag["moe"]) {
		if mm := asMap(m); mm != nil {
			moeLines = append(moeLines, mm)
		}
	}
	phaseTokS, phaseElapsedS := BenchPhaseMetrics(o, bench)
	stepRecords := BuildStepProfiles(hw, moeLines, phaseTokS, phaseElapsedS, physics, "candidate_B:llama-server_log:T4X2_OBS_MOE")
	stepPath, _ := WriteStepProfiles(obsDir, stepRecords)
	phaseMetrics := map[string]any{}
	for _, rec := range stepRecords {
		phaseMetrics[strVal(rec["phase"])] = rec["roofline"]
	}
	receipt["step_profiles"] = map[string]any{
		"path": stepPath, "count": len(stepRecords), "written": stepPath != "",
		"phase_tok_s": ptrMapAny(phaseTokS), "phase_elapsed_s": ptrMapAny(phaseElapsedS),
		"records": stepRecords,
	}
	receipt["roofline"] = map[string]any{
		"constants": RooflineConstants(hw), "model_physics": physics, "phase_metrics": phaseMetrics,
	}
	// Dump check: fragment records win; else collect from backend objs/files.
	if fragDump := asMap(frag["dump_layer"]); fragDump != nil && asList(fragDump["records"]) != nil {
		receipt["dump_layer"] = fragDump
	} else {
		var backendDumps []map[string]any
		for _, m := range asList(frag["dump_layers"]) {
			if mm := asMap(m); mm != nil {
				backendDumps = append(backendDumps, mm)
			}
		}
		receipt["dump_layer"] = CollectLayerDumps(o.DumpLayer, o.DumpLayerRef, o.Mode, obsDir, backendDumps)
	}
	moeSummary := map[string]any{"present": len(moeLines) > 0, "lines": len(moeLines)}
	if fragMoe := asMap(frag["moe_telemetry"]); fragMoe != nil {
		for k, v := range fragMoe {
			moeSummary[k] = v
		}
	} else if len(moeLines) > 0 {
		norm := NormalizeMoeRecord(moeLines[len(moeLines)-1])
		for k, v := range norm {
			moeSummary[k] = v
		}
	}
	receipt["moe_telemetry"] = moeSummary
	// Scalar receipt fields (python receipt.update keys).
	for _, k := range []string{"p2p_matrix", "ar_count", "cgroup", "vram_peak_mib", "ledger_mib", "pinned_mib",
		"teardown_vram_mib", "meta_split1_syncs", "host_call_overhead_pct",
		"host_call_us_per_layer", "counters_wired", "gguf_fd_closed",
		"gguf_post_boot_read_bytes", "rchar_delta", "throughput", "nvidia_smi", "ps",
		"nsys_residual_pct", "oom_kill"} {
		if v, ok := frag[k]; ok {
			receipt[k] = v
		}
	}
	if receipt["throughput"] == nil {
		receipt["throughput"] = benchThroughput(o, bench)
	}
	receipt["receipt_path"] = outPath
	receipt["checks"] = map[string]any{
		"parity_64_exact":       parity["pass"] == true,
		"dump_layer":            dumpPassFlags(receipt),
		"benchmark":             bench["pass"] == true,
		"moe_telemetry_present": len(moeLines) > 0,
		"step_profiles_written": stepPath != "",
		"roofline_present":      len(stepRecords) > 0,
	}
	var failures []any
	for _, f := range asList(parity["failures"]) {
		failures = append(failures, f)
	}
	for _, f := range asList(bench["failures"]) {
		failures = append(failures, f)
	}
	receipt["failures"] = failures
}

func ptrMapAny(m map[string]*float64) map[string]any {
	out := map[string]any{}
	for k, v := range m {
		out[k] = nullableFloatPtr(v)
	}
	return out
}

func dumpPassFlags(receipt map[string]any) bool {
	d := asMap(receipt["dump_layer"])
	return d != nil && d["pass"] == true
}

func benchThroughput(o E2EOptions, bench map[string]any) map[string]any {
	median := func(cid string) any {
		cases := asMap(bench["cases"])
		rec := asMap(cases[cid])
		if rec == nil {
			return nil
		}
		sum := asMap(rec["summary"])
		b := asMap(sum["B"])
		if b == nil {
			return nil
		}
		return b["median_tok_s"]
	}
	tgCase := ""
	if len(o.TGTokens) > 0 {
		mx := o.TGTokens[0]
		for _, n := range o.TGTokens {
			if n > mx {
				mx = n
			}
		}
		tgCase = fmt.Sprintf("tg_n%d", mx)
	}
	decode := median(tgCase)
	out := map[string]any{
		"decode_tok_s": decode, "pp256_tok_s": median("pp_m256"), "pp1024_tok_s": median("pp_m1024"),
		"full_decode_tok_s": nil, "cap20_decode_tok_s": nil,
	}
	if o.Mode == "full" {
		out["full_decode_tok_s"] = decode
	} else {
		out["cap20_decode_tok_s"] = decode
	}
	return out
}
