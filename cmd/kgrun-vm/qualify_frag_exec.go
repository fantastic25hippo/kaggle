package main

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

// ---- backend log telemetry (MOE lines + layer dumps) ----

func vmDecodeObjAt(text string, start int) map[string]any {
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

func vmParseMoeLines(text string) []map[string]any {
	out := []map[string]any{}
	for _, line := range strings.Split(text, "\n") {
		if !strings.Contains(line, "T4X2_OBS_MOE") {
			continue
		}
		phase := ""
		if strings.Contains(line, "T4X2_OBS_MOE_PP") {
			phase = "pp"
		} else if strings.Contains(line, "T4X2_OBS_MOE_TG") {
			phase = "tg"
		}
		marker := strings.Index(line, "T4X2_OBS_MOE")
		rest := line[marker+len("T4X2_OBS_MOE"):]
		brace := strings.Index(rest, "{")
		if brace < 0 {
			continue
		}
		obj := vmDecodeObjAt(line, marker+len("T4X2_OBS_MOE")+brace)
		if obj == nil {
			continue
		}
		if ep, ok := obj["phase"].(string); ok {
			switch strings.ToLower(ep) {
			case "pp", "prefill":
				phase = "pp"
			case "tg", "decode":
				phase = "tg"
			}
		}
		if phase != "" {
			obj["phase"] = phase
		}
		out = append(out, obj)
	}
	return out
}

func vmParseDumpLines(text string) []map[string]any {
	out := []map[string]any{}
	for _, line := range strings.Split(text, "\n") {
		for _, marker := range []string{"T4X2_LAYER_TAP", "T4X2_CB_EVAL", "T4X2_LAYER_DUMP"} {
			mi := strings.Index(line, marker)
			if mi < 0 {
				continue
			}
			brace := strings.Index(line[mi:], "{")
			if brace < 0 {
				break
			}
			if obj := vmDecodeObjAt(line, mi+brace); obj != nil {
				out = append(out, obj)
			}
			break
		}
	}
	return out
}

func vmReadRchar(procRoot string, pid int) *int64 {
	if pid <= 0 {
		return nil
	}
	kv := readKVFile(filepath.Join(procRoot, fmt.Sprint(pid), "io"))
	if kv == nil {
		return nil
	}
	v, ok := kv["rchar"]
	if !ok {
		return nil
	}
	return &v
}

func vmFullEnv(tpCache int, launchEnv map[string]string, obsSubdir string) []string {
	env := map[string]string{}
	for _, kv := range os.Environ() {
		if k, v, ok := strings.Cut(kv, "="); ok {
			if tpCache == 1 && k == "GGML_CUDA_DISABLE_GRAPHS" {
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
		env["T4X2_TP_CACHE"] = "1"
	}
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

func vmLaunchHasSpill(l *vmLaunch) bool {
	if l == nil {
		return false
	}
	if l.HasSpill != nil {
		return *l.HasSpill
	}
	return l.SpilledRoutedGiB > 1e-9
}

// vmTeardownCheck mirrors gpu_teardown_check (hard bar 256 MiB).
func vmTeardownCheck(mon *gpuMonitor, post map[int]gpuRow) (map[string]any, []float64, []float64) {
	snap := mon.snapshot()
	peakStr := map[string]any{}
	for k, v := range snap.PeakMiB {
		peakStr[k] = v
	}
	if !snap.Available || len(post) == 0 {
		errTxt := "no GPU telemetry"
		if !snap.Available {
			errTxt = "nvidia-smi unavailable"
		}
		return map[string]any{
			"available": snap.Available, "peak_mib": peakStr, "samples": snap.Samples,
			"post_teardown_mib": map[string]any{}, "hard_bar_mib": 256.0,
			"within_hard_bar": false, "at_target_0_0": false, "pass": false, "error": errTxt,
		}, nil, []float64{}
	}
	idxs := make([]int, 0, len(post))
	for idx := range post {
		idxs = append(idxs, idx)
	}
	sort.Ints(idxs)
	postStr := map[string]any{}
	peakList := []float64{}
	postList := []float64{}
	within, atTarget := true, true
	peakByIdx := map[int]float64{}
	for idx, row := range post {
		p := row.UsedMiB
		if f, ok := finiteNumber(snap.PeakMiB[fmt.Sprint(idx)]); ok && f > p {
			p = f
		}
		peakByIdx[idx] = p
	}
	for _, idx := range idxs {
		used := post[idx].UsedMiB
		postStr[fmt.Sprint(idx)] = used
		peakList = append(peakList, peakByIdx[idx])
		postList = append(postList, used)
		if used > 256 {
			within = false
		}
		if used != 0 {
			atTarget = false
		}
	}
	peakOut := map[string]any{}
	for idx, v := range peakByIdx {
		peakOut[fmt.Sprint(idx)] = v
	}
	return map[string]any{
		"available": true, "peak_mib": peakOut, "samples": snap.Samples,
		"post_teardown_mib": postStr, "hard_bar_mib": 256.0,
		"within_hard_bar": within, "at_target_0_0": atTarget, "pass": within,
	}, peakList, postList
}

func vmResolveBinary(launch *vmLaunch, topLevel string) string {
	if launch != nil && launch.Binary != "" {
		return launch.Binary
	}
	return topLevel
}

func vmLaunchArgs(l *vmLaunch) []string {
	if l == nil {
		return nil
	}
	return l.LaunchArgs
}

func vmLaunchEnv(l *vmLaunch) map[string]string {
	if l == nil {
		return nil
	}
	return l.Env
}

// runQualifyFragment executes the dual-backend A/B lifecycle and
// answers with the receipt fragment consumed by
// internal/qualify.mergeReceiptFragment.
func runQualifyFragment(ctx context.Context, cfg qualifyConfig, deps qualifyDeps) (map[string]any, error) {
	if cfg.Mode == "" {
		cfg.Mode = "full"
	}
	if cfg.Repeats <= 0 {
		cfg.Repeats = 3
	}
	if len(cfg.PPLengths) == 0 {
		cfg.PPLengths = []int{256, 1024}
	}
	if len(cfg.TGTokens) == 0 {
		cfg.TGTokens = []int{64, 256}
	}
	binB := vmResolveBinary(cfg.LaunchB, cfg.Backend)
	if binB == "" {
		binB = vmResolveBinary(cfg.LaunchB, cfg.BackendA)
	}
	binA := vmResolveBinary(cfg.LaunchA, cfg.BackendA)
	if binA == "" {
		binA = vmResolveBinary(cfg.LaunchA, cfg.Backend)
	}
	if binA == "" || binB == "" {
		return nil, fmt.Errorf("qualify-vm fragment mode: backend binary required (set backend/backend_a or launch_a/launch_b binary)")
	}
	host := cfg.Host
	if host == "" {
		host = "127.0.0.1"
	}
	obsDir := cfg.ObsDir
	if obsDir == "" {
		tmp, err := os.MkdirTemp("", "kgrun_vm_qualify_")
		if err != nil {
			return nil, err
		}
		obsDir = tmp
	}
	timeout := secondsOr(cfg.TimeoutSec, 900*time.Second)
	startupTimeout := secondsOr(cfg.StartupTimeoutSec, 900*time.Second)
	cgStart := readCgroup(deps.cgroupRoot, deps.procSelf)
	mon := newGPUMonitor(deps.gpuQueryFn)
	mon.start()
	mkDaemon := func(name, binary string, launch *vmLaunch, sub string) *backendDaemon {
		subDir := filepath.Join(obsDir, sub)
		return &backendDaemon{
			name: name, binary: binary, launchArgs: vmLaunchArgs(launch),
			env: vmFullEnv(cfg.T4X2TPCache, vmLaunchEnv(launch), subDir), envFull: true,
			host: host, obsDir: subDir,
			startBackend: deps.startBackend, startupTimeout: startupTimeout,
			requestTimeout: timeout, httpClient: deps.httpClient,
		}
	}
	dB := mkDaemon("B", binB, cfg.LaunchB, "backend_b")
	dA := mkDaemon("A", binA, cfg.LaunchA, "backend_a")
	parity := map[string]any{"mode": cfg.Mode, "max_abs_limit": 0.02, "prompts": []any{}, "pass": false, "failures": []string{"not run"}}
	if cfg.Mode != "full" {
		parity["max_abs_limit"] = 0.10
	}
	bench := map[string]any{"order": nil, "repeats": cfg.Repeats, "cases": map[string]any{}, "pp": map[string]any{}, "tg": map[string]any{}, "pass": false, "failures": []string{"not run"}}
	var rcharBoot, rcharEnd *int64
	ggufClosedLive := false
	var startErr error
	if err := dB.start(); err != nil {
		startErr = err
	} else if err := dA.start(); err != nil {
		startErr = err
	}
	if startErr == nil {
		bPid := 0
		if dB.proc != nil {
			bPid = dB.proc.Pid()
		}
		rcharBoot = vmReadRchar(deps.procRoot, bPid)
		openFDs, fdErr := ggufFdsOpen(deps.procRoot, bPid)
		ggufClosedLive = bPid > 0 && fdErr == nil && openFDs == 0
		complete := func(d *backendDaemon) vmCompleter {
			return func(prompt string, nPredict int) (*completionResult, error) {
				return d.complete(ctx, prompt, nPredict)
			}
		}
		parity = vmRunParity(cfg.Mode, cfg.Prompts, complete(dB))
		bench = vmRunBench(cfg, map[string]vmCompleter{"A": complete(dA), "B": complete(dB)})
		rcharEnd = vmReadRchar(deps.procRoot, bPid)
	}
	dB.shutdown()
	logB := dB.logTail(1 << 22)
	dA.shutdown()
	logA := dA.logTail(1 << 22)
	mon.stop()
	time.Sleep(500 * time.Millisecond)
	post := mon.query()
	if startErr != nil {
		return nil, fmt.Errorf("backend startup failed: %w", startErr)
	}
	gpuCheck, peakList, postList := vmTeardownCheck(mon, post)
	cgEnd := readCgroup(deps.cgroupRoot, deps.procSelf)
	moeB := vmParseMoeLines(logB)
	moeA := vmParseMoeLines(logA)
	dumps := append(vmParseDumpLines(logB), vmParseDumpLines(logA)...)
	required := vmLaunchHasSpill(cfg.LaunchB)
	moeSummary := map[string]any{
		"present": len(moeB) > 0, "lines": len(moeB),
		"candidate_has_spill": required, "required": required,
		"reference_lines": len(moeA), "counters_wired": false,
	}
	var lastMoe map[string]any
	if len(moeB) > 0 {
		lastMoe = moeB[len(moeB)-1]
		wired := true
		for _, k := range []string{"sync_counter", "graph_recapture_count", "spilled_expert_cpu_fallback_count", "hot_eviction_on_miss_count", "exposed_h2d_ms"} {
			if k == "exposed_h2d_ms" {
				moeSummary[k] = vmNullableFloat(lastMoe[k])
			} else {
				moeSummary[k] = vmFirstInt(lastMoe, k)
			}
			if lastMoe[k] == nil {
				wired = false
			}
		}
		if cw, ok := lastMoe["counters_wired"].(bool); ok && !cw {
			wired = false
		}
		moeSummary["exposed_h2d_ms_present"] = vmNullableFloat(lastMoe["exposed_h2d_ms"]) != nil
		moeSummary["counters_wired"] = wired
		if v := lastMoe["ledger_mib"]; v != nil {
			moeSummary["ledger_mib"] = v
		}
		if b, ok := lastMoe["gguf_fd_closed"].(bool); ok {
			moeSummary["gguf_fd_closed"] = b
		} else {
			moeSummary["gguf_fd_closed"] = nil
		}
		moeSummary["meta_split1_syncs"] = vmFirstInt(lastMoe, "meta_split1_syncs")
		for _, k := range []string{"pinned_mib", "host_call_overhead_pct", "host_call_us_per_layer"} {
			moeSummary[k] = vmNullableFloat(lastMoe[k])
		}
		moeSummary["gguf_post_boot_read_bytes"] = vmFirstInt(lastMoe, "gguf_post_boot_read_bytes")
	}
	ggufClosed := ggufClosedLive
	if lastMoe != nil {
		if b, ok := lastMoe["gguf_fd_closed"].(bool); ok && !b {
			ggufClosed = false
		}
	}
	var rcharDelta any
	if rcharBoot != nil && rcharEnd != nil {
		rcharDelta = *rcharEnd - *rcharBoot
	}
	peaks := []int64{}
	if cgStart.MemoryPeak != nil {
		peaks = append(peaks, *cgStart.MemoryPeak)
	}
	if cgEnd.MemoryPeak != nil {
		peaks = append(peaks, *cgEnd.MemoryPeak)
	}
	var peakMax any
	var peakMaxMiB any
	if len(peaks) > 0 {
		mx := peaks[0]
		for _, v := range peaks {
			if v > mx {
				mx = v
			}
		}
		peakMax = mx
		peakMaxMiB = float64(mx) / 1048576.0
	}
	var anonMiB, fileMiB any
	if cgEnd.Anon != nil {
		anonMiB = float64(*cgEnd.Anon) / 1048576.0
	}
	if cgEnd.File != nil {
		fileMiB = float64(*cgEnd.File) / 1048576.0
	}
	cgroupFrag := map[string]any{
		"available": cgEnd.Available,
		"start":     cgStart, "end": cgEnd,
		"memory_current": nil, "memory_peak": peakMax,
		"anon": nil, "file": nil,
		"anon_mib": anonMiB, "file_mib": fileMiB, "memory_peak_mib": peakMaxMiB,
		"oom_kill": nil, "oom_kill_zero": cgEnd.OOMKill != nil && *cgEnd.OOMKill == 0,
	}
	if cgEnd.MemoryCurrent != nil {
		cgroupFrag["memory_current"] = *cgEnd.MemoryCurrent
	}
	if cgEnd.Anon != nil {
		cgroupFrag["anon"] = *cgEnd.Anon
	}
	if cgEnd.File != nil {
		cgroupFrag["file"] = *cgEnd.File
	}
	if cgEnd.OOMKill != nil {
		cgroupFrag["oom_kill"] = *cgEnd.OOMKill
	}
	var capMap map[string]any
	if cfg.LaunchB != nil {
		capMap = cfg.LaunchB.Capacity
	}
	var ledger any
	for _, src := range []map[string]any{capMap, lastMoe} {
		for _, k := range []string{"ledger_mib", "per_gpu_ledger_mib", "vram_ledger_mib"} {
			if v := src[k]; v != nil {
				ledger = v
				break
			}
		}
		if ledger != nil {
			break
		}
	}
	tgCase := ""
	if len(cfg.TGTokens) > 0 {
		mx := cfg.TGTokens[0]
		for _, n := range cfg.TGTokens {
			if n > mx {
				mx = n
			}
		}
		tgCase = fmt.Sprintf("tg_n%d", mx)
	}
	decode := vmBenchMedian(bench, tgCase)
	throughput := map[string]any{
		"decode_tok_s": decode, "pp256_tok_s": vmBenchMedian(bench, "pp_m256"),
		"pp1024_tok_s":      vmBenchMedian(bench, "pp_m1024"),
		"full_decode_tok_s": nil, "cap20_decode_tok_s": nil,
	}
	if cfg.Mode == "full" {
		throughput["full_decode_tok_s"] = decode
	} else {
		throughput["cap20_decode_tok_s"] = decode
	}
	ps := psCleanCheck(binB, os.Getpid(), deps.psRun)
	frag := map[string]any{
		"parity": parity, "benchmark": bench, "throughput": throughput,
		"moe": moeToAny(moeB), "dump_layers": moeToAny(dumps),
		"cgroup": cgroupFrag, "teardown_vram_mib": postList,
		"moe_telemetry":             moeSummary,
		"gguf_fd_closed":            ggufClosed,
		"gguf_post_boot_read_bytes": moeSummary["gguf_post_boot_read_bytes"],
		"rchar_delta":               rcharDelta,
		"counters_wired":            moeSummary["counters_wired"],
		"pinned_mib":                moeSummary["pinned_mib"],
		"meta_split1_syncs":         moeSummary["meta_split1_syncs"],
		"host_call_overhead_pct":    moeSummary["host_call_overhead_pct"],
		"host_call_us_per_layer":    moeSummary["host_call_us_per_layer"],
		"ledger_mib":                ledger,
		"vram_peak_mib":             peakList,
		"nvidia_smi":                gpuCheck,
		"ps":                        ps,
	}
	if cfg.LaunchB != nil && cfg.LaunchB.P2P != nil {
		frag["p2p_matrix"] = *cfg.LaunchB.P2P
	}
	if cfg.LaunchB != nil && cfg.LaunchB.Capacity != nil {
		if v, ok := cfg.LaunchB.Capacity["ar_count"]; ok {
			frag["ar_count"] = v
		} else if v, ok := cfg.LaunchB.Capacity["allreduce_count"]; ok {
			frag["ar_count"] = v
		}
	}
	if cgEnd.OOMKill != nil {
		frag["oom_kill"] = *cgEnd.OOMKill
	}
	return frag, nil
}

func moeToAny(in []map[string]any) []any {
	out := make([]any, len(in))
	for i, m := range in {
		out[i] = m
	}
	return out
}
