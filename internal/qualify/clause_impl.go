package qualify

import (
	"fmt"
	"math"
)

// Per-clause implementations for EvaluateReceiptOK (see clauses.go).

func clause1Parity(receipt map[string]any, isFull bool) (bool, string) {
	limitLP := CapMaxAbsLogP
	if isFull {
		limitLP = FullMaxAbsLogP
	}
	parity := asMap(receipt["parity"])
	prompts := asList(parity["prompts"])
	dump := asMap(receipt["dump_layer"])
	records := asList(dump["records"])
	var dumpChecked any
	if v, ok := dump["checked"]; ok {
		dumpChecked = v
	} else {
		dumpChecked = len(records)
	}
	dumpOK := isNumVal(dumpChecked) && *Fnum(dumpChecked) > 0 && len(records) > 0
	if dumpOK {
		for _, rv := range records {
			rec, ok := rv.(map[string]any)
			if !ok {
				dumpOK = false
				break
			}
			rel := Fnum(firstPresent(rec, "relative_L2", "relative_l2", "rel_L2"))
			mad := Fnum(firstPresent(rec, "max_abs", "max_abs_diff", "max_abs_lp"))
			if rel == nil || mad == nil || *rel > 1e-2 || *mad > limitLP {
				dumpOK = false
				break
			}
		}
	}
	if len(prompts) < 3 {
		return false, fmt.Sprintf("clause1 governing parity: need >=3 prompts, got %d", len(prompts))
	}
	for _, pv := range prompts {
		p, ok := pv.(map[string]any)
		if !ok {
			return false, "clause1 governing parity: malformed prompt record"
		}
		pid := p["id"]
		if _, present := p["id"]; !present {
			pid = "?"
		}
		expIDs := orPick(p["expected_token_ids"], p["expected_ids"])
		actIDs := orPick(p["actual_token_ids"], p["actual_ids"], p["generated_token_ids"])
		expList, expOK := expIDs.([]any)
		actList, actOK := actIDs.([]any)
		if !expOK || !actOK {
			return false, fmt.Sprintf("clause1 governing parity: prompt %s missing token id lists", pyStr(pid))
		}
		if len(expList) < 256 {
			return false, fmt.Sprintf("clause1 governing parity: prompt %s only %d expected tokens (<256)", pyStr(pid), len(expList))
		}
		if len(actList) != len(expList) {
			return false, fmt.Sprintf("clause1 governing parity: prompt %s token count %d != %d", pyStr(pid), len(actList), len(expList))
		}
		mx := Fnum(p["max_abs_chosen_logprob_diff"])
		if (mx != nil && *mx > limitLP) || p["logprob_ok"] == false {
			return false, fmt.Sprintf("clause1 governing parity: prompt %s chosen-logprob max_abs %s > %s", pyStr(pid), pyRepr(fval(mx)), pyRepr(limitLP))
		}
		margins := orPick(p["margins"], p["actual_margins"])
		expMargins := p["expected_margins"]
		for i := range actList {
			a, e := actList[i], expList[i]
			if pyEqual(a, e) {
				continue
			}
			var m *float64
			if em, ok := expMargins.([]any); ok && i < len(em) {
				m = Fnum(em[i])
			}
			if m == nil {
				if ml, ok := margins.([]any); ok && i < len(ml) {
					m = Fnum(ml[i])
				}
			}
			if m == nil || *m >= 0.05 {
				return false, fmt.Sprintf("clause1 governing parity: prompt %s token %d mismatch (actual=%s expected=%s) with margin=%s >= 0.05 or missing", pyStr(pid), i, pyRepr(a), pyRepr(e), pyRepr(fval(m)))
			}
			if !dumpOK {
				return false, fmt.Sprintf("clause1 governing parity: prompt %s token %d tie mismatch (margin=%s < 0.05) without dump-layer proof (per-layer rel_L2 <= 1e-2 and max_abs_lp <= %s)", pyStr(pid), i, pyRepr(*m), pyRepr(limitLP))
			}
		}
	}
	return true, "clause1 governing parity FAILED"
}

func isNumVal(v any) bool { return Fnum(v) != nil }

func fval(f *float64) any {
	if f == nil {
		return nil
	}
	return *f
}

// firstPresent returns rec[k] for the first key present (even if null),
// mirroring nested dict.get(key, fallback) chains.
func firstPresent(m map[string]any, keys ...string) any {
	for _, k := range keys {
		if v, ok := m[k]; ok {
			return v
		}
	}
	return nil
}

func clause3Cgroup(receipt map[string]any, hw map[string]any) (bool, string) {
	cg := asMap(receipt["cgroup"])
	oom := pick(receipt, []string{"oom_kill"}, []string{"cgroup", "oom_kill"})
	anonMiB := Fnum(cg["anon_mib"])
	fileMiB := Fnum(cg["file_mib"])
	peakMiB := Fnum(cg["memory_peak_mib"])
	if anonMiB == nil && isNum(cg["anon"]) {
		v := *Fnum(cg["anon"]) / 1048576.0
		anonMiB = &v
	}
	if fileMiB == nil && isNum(cg["file"]) {
		v := *Fnum(cg["file"]) / 1048576.0
		fileMiB = &v
	}
	if peakMiB == nil && isNum(cg["memory_peak"]) {
		v := *Fnum(cg["memory_peak"]) / 1048576.0
		peakMiB = &v
	}
	ceiling := Fnum(hw["host_ram_ceiling_mib"])
	headroom := Fnum(hw["host_ram_headroom_mib"])
	var sum any
	if anonMiB != nil && fileMiB != nil {
		s := *anonMiB + *fileMiB
		sum = s
	}
	ok := pyEqual(oom, 0) && ceiling != nil && headroom != nil &&
		anonMiB != nil && fileMiB != nil && peakMiB != nil &&
		(*anonMiB+*fileMiB) <= (*ceiling-*headroom) && *peakMiB <= (*ceiling-*headroom)
	return ok, fmt.Sprintf("clause3 cgroup safety: oom_kill=%s anon+file_mib=%s memory_peak_mib=%s ceiling=%s headroom=%s",
		pyRepr(oom), pyRepr(sum), pyRepr(fval(peakMiB)), pyRepr(fval(ceiling)), pyRepr(fval(headroom)))
}

func clause4VRAM(receipt map[string]any, hw map[string]any, isFull bool) (bool, string) {
	peaks := gpuList(pick(receipt, []string{"vram_peak_mib"}, []string{"gpu_peak_mib"}, []string{"vram", "peak_mib"}, []string{"vram", "cuda_peak_mib"}, []string{"nvidia_smi", "peak_mib"}))
	ledger := gpuList(pick(receipt, []string{"ledger_mib"}, []string{"vram", "ledger_mib"}))
	var vramLimit *float64
	limitName := "safety_ceiling_mib"
	if !isFull {
		vramLimit = Fnum(hw["engine_cap20_guard_mib"])
		limitName = "engine_cap20_guard_mib"
	} else {
		vramLimit = Fnum(hw["safety_ceiling_mib"])
		if vramLimit == nil {
			per := Fnum(hw["vram_per_gpu_mib"])
			hd := Fnum(hw["vram_safety_headroom_mib"])
			if per != nil && hd != nil {
				v := *per - *hd
				vramLimit = &v
			}
		}
	}
	if peaks == nil || vramLimit == nil {
		return false, fmt.Sprintf("clause4 VRAM: peaks=%s %s=%s (missing)", pyRepr(peaksVal(peaks)), limitName, pyRepr(fval(vramLimit)))
	}
	for _, pk := range peaks {
		if pk > *vramLimit {
			return false, fmt.Sprintf("clause4 VRAM: peak_mib=%s exceeds %s=%s", pyRepr(peaks), limitName, pyRepr(*vramLimit))
		}
	}
	if ledger == nil || len(ledger) != len(peaks) {
		return false, fmt.Sprintf("clause4 ledger closure: ledger_mib=%s peaks=%s (missing/mismatch)", pyRepr(ledgerVal(ledger)), pyRepr(peaks))
	}
	for i := range peaks {
		if math.Abs(peaks[i]-ledger[i]) > 256.0 {
			return false, fmt.Sprintf("clause4 ledger closure: abs(cuda_peak - ledger) > 256 MiB/GPU peaks=%s ledger=%s", pyRepr(peaks), pyRepr(ledger))
		}
	}
	return true, ""
}

func peaksVal(v []float64) any {
	if v == nil {
		return nil
	}
	return v
}
func ledgerVal(v []float64) any { return peaksVal(v) }

func teardownVal(receipt map[string]any) any {
	v := pick(receipt, []string{"teardown_vram_mib"}, []string{"vram", "teardown_mib"})
	if v != nil {
		return v
	}
	return gpuList(deepGet(receipt, "nvidia_smi", "post_teardown_mib"))
}

func clause6Teardown(receipt map[string]any) bool {
	teardown := teardownVal(receipt)
	switch x := teardown.(type) {
	case []any:
		if len(x) != 2 {
			return false
		}
		for _, e := range x {
			if !fnumEq(e, 0.0) {
				return false
			}
		}
		return true
	case []float64:
		if len(x) != 2 {
			return false
		}
		return x[0] == 0.0 && x[1] == 0.0
	}
	return false
}

func clause7GraphSync(receipt map[string]any) (bool, string) {
	metaSyncs := pick(receipt, []string{"meta_split1_syncs"}, []string{"graph_sync", "meta_split1_syncs"}, []string{"moe_telemetry", "meta_split1_syncs"})
	hcPct := Fnum(pick(receipt, []string{"host_call_overhead_pct"}, []string{"graph_sync", "host_call_overhead_pct"}, []string{"moe_telemetry", "host_call_overhead_pct"}))
	hcUs := Fnum(pick(receipt, []string{"host_call_us_per_layer"}, []string{"graph_sync", "host_call_us_per_layer"}, []string{"moe_telemetry", "host_call_us_per_layer"}))
	ok := fnumEq(metaSyncs, 0.0) && hcPct != nil && *hcPct <= 2.0 && hcUs != nil && *hcUs <= 6.0
	return ok, fmt.Sprintf("clause7 graph & sync: meta_split1_syncs=%s (need 0) host_call_overhead_pct=%s (need <=2.0) host_call_us_per_layer=%s (need <=6.0)",
		pyRepr(metaSyncs), pyRepr(fval(hcPct)), pyRepr(fval(hcUs)))
}

func clause8Counters(receipt map[string]any) (bool, string) {
	moe := asMap(receipt["moe_telemetry"])
	syncC := pick(receipt, []string{"sync_counter"}, []string{"moe_telemetry", "sync_counter"}, []string{"obs_final", "sync_counter"})
	recaptureC := pick(receipt, []string{"graph_recapture_count"}, []string{"moe_telemetry", "graph_recapture_count"}, []string{"obs_final", "graph_recapture_count"})
	spilledC := pick(receipt, []string{"spilled_expert_cpu_fallback_count"}, []string{"moe_telemetry", "spilled_expert_cpu_fallback_count"}, []string{"obs_final", "spilled_expert_cpu_fallback_count"})
	hotC := pick(receipt, []string{"hot_eviction_on_miss_count"}, []string{"moe_telemetry", "hot_eviction_on_miss_count"}, []string{"obs_final", "hot_eviction_on_miss_count"})
	exposed := pick(receipt, []string{"exposed_h2d_ms"}, []string{"moe_telemetry", "exposed_h2d_ms"}, []string{"obs_final", "exposed_h2d_ms"})
	wired := pick(receipt, []string{"counters_wired"}, []string{"moe_telemetry", "counters_wired"}, []string{"obs_final", "counters_wired"})
	exposedPresent := moe["exposed_h2d_ms_present"]
	nsysSyncs := Fnum(pick(receipt,
		[]string{"nsys", "cudaStreamSynchronize_calls"},
		[]string{"nsys", "meta_split1_cudaStreamSynchronize_calls"},
		[]string{"nsys_full", "cudaStreamSynchronize_calls"},
		[]string{"nsys_cap20", "cudaStreamSynchronize_calls"},
	))
	unwiredZeroSync := nsysSyncs != nil && *nsysSyncs > 0 && fnumEq(syncC, 0.0)
	ok := wired == true && !unwiredZeroSync && Fnum(syncC) != nil && Fnum(recaptureC) != nil &&
		fnumEq(spilledC, 0.0) && fnumEq(hotC, 0.0) && Fnum(exposed) != nil && exposedPresent != false
	if unwiredZeroSync {
		return false, fmt.Sprintf("clause8 counters: unwired constant-zero sync_counter=0 contradicts nsys cudaStreamSynchronize_calls=%s", pyRepr(*nsysSyncs))
	}
	return ok, fmt.Sprintf("clause8 counters: counters_wired=%s sync_counter=%s graph_recapture_count=%s spilled_expert_cpu_fallback_count=%s hot_eviction_on_miss_count=%s exposed_h2d_ms=%s (missing/unwired counter = FAIL, spilled/hot must == 0)",
		pyRepr(wired), pyRepr(syncC), pyRepr(recaptureC), pyRepr(spilledC), pyRepr(hotC), pyRepr(exposed))
}

func clause9Throughput(receipt map[string]any, hw map[string]any, phaseProfile string, modeVal any) (bool, string) {
	_ = hw
	isCap := modeVal != "full"
	mode := "full"
	if isCap {
		mode = "cap"
	}
	thr := asMap(receipt["throughput"])
	p2pMatrix := pick(receipt, []string{"p2p_matrix"}, []string{"launch_b", "p2p"})
	arCount := pick(receipt, []string{"ar_count"}, []string{"capacity", "ar_count"}, []string{"launch_b", "capacity", "ar_count"})
	arNum := Fnum(arCount)
	var decodeVal *float64
	if isCap {
		decodeVal = Fnum(thr["cap20_decode_tok_s"])
	} else {
		decodeVal = Fnum(thr["full_decode_tok_s"])
	}
	if decodeVal == nil {
		decodeVal = Fnum(thr["decode_tok_s"])
	}
	pp256Val := Fnum(thr["pp256_tok_s"])
	pp1024Val := Fnum(thr["pp1024_tok_s"])
	var p2pArg any
	if p2pMatrix != nil {
		p2pArg = pyTruthy(p2pMatrix)
	}
	var arArg *int64
	if arNum != nil {
		n := int64(*arNum)
		arArg = &n
	}
	bars, err := ThroughputBarsFor(phaseProfile, p2pArg, arArg, mode)
	if err != nil {
		return false, fmt.Sprintf("clause9 throughput: %s", err.Error())
	}
	prefix := fmt.Sprintf("clause9 throughput (%s, p2p_matrix=%s, mode=%s)", phaseProfile, pyRepr(p2pMatrix), mode)
	if decodeVal == nil || *decodeVal < bars.DecodeTokS {
		return false, fmt.Sprintf("%s: decode_tok_s=%s < bar %s", prefix, pyRepr(fval(decodeVal)), pyRepr(bars.DecodeTokS))
	}
	if bars.PP256TokS != nil && (pp256Val == nil || *pp256Val < *bars.PP256TokS) {
		return false, fmt.Sprintf("%s: pp256_tok_s=%s < bar %s", prefix, pyRepr(fval(pp256Val)), pyRepr(*bars.PP256TokS))
	}
	if pp1024Val == nil || *pp1024Val < bars.PP1024TokS {
		return false, fmt.Sprintf("%s: pp1024_tok_s=%s < bar %s", prefix, pyRepr(fval(pp1024Val)), pyRepr(bars.PP1024TokS))
	}
	return true, "clause9 throughput FAILED"
}
