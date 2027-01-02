package main

import (
	"reflect"
	"testing"
)

func TestVMResolveLedgerFallbackAndPrecedence(t *testing.T) {
	t.Parallel()
	moeLine := `T4X2_OBS_MOE {"gguf_fd_closed":true,"gguf_post_boot_read_bytes":0,"pinned_mib":258.00,"ledger_mib":[13493.00,13493.00],"meta_split1_syncs":0,"host_call_overhead_pct":0.15,"host_call_us_per_layer":1.92,"sync_counter":0,"graph_recapture_count":0,"spilled_expert_cpu_fallback_count":0,"hot_eviction_on_miss_count":0,"exposed_h2d_ms":12.34,"counters_wired":true}`
	parsed := vmParseMoeLines(moeLine)
	if len(parsed) != 1 {
		t.Fatalf("vmParseMoeLines len=%d want 1", len(parsed))
	}
	lastMoe := parsed[0]
	if lastMoe["gguf_fd_closed"] != true || lastMoe["counters_wired"] != true {
		t.Fatalf("booleans not parsed: %+v", lastMoe)
	}

	// Fallback to lastMoe["ledger_mib"] when LaunchB.Capacity does not provide it.
	gotFallback := vmResolveLedger(&vmLaunch{}, lastMoe)
	wantFallback := []any{13493.0, 13493.0}
	if !reflect.DeepEqual(gotFallback, wantFallback) {
		t.Fatalf("fallback ledger=%v want %v", gotFallback, wantFallback)
	}

	// Precedence: LaunchB.Capacity wins when present.
	capLedger := []any{13600.0, 13600.0}
	gotCap := vmResolveLedger(&vmLaunch{Capacity: map[string]any{"ledger_mib": capLedger}}, lastMoe)
	if !reflect.DeepEqual(gotCap, capLedger) {
		t.Fatalf("capacity ledger=%v want %v", gotCap, capLedger)
	}

	// Nil when neither provides ledger_mib.
	if gotNil := vmResolveLedger(&vmLaunch{}, map[string]any{}); gotNil != nil {
		t.Fatalf("expected nil ledger, got %v", gotNil)
	}
}
