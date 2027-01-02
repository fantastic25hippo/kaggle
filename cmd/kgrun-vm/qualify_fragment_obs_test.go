package main

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestQualifyFragmentFullAndCap20LedgerFallback(t *testing.T) {
	if _, err := exec.LookPath("python3"); err != nil {
		t.Skip("python3 required for fake backend")
	}
	cases := []struct {
		name     string
		mode     string
		obsLine  string
		wantLed0 float64
		wantLed1 float64
		wantSync int64
		wantRec  int64
		wantExp  float64
		wantUs   float64
		wantPct  float64
	}{
		{
			name:     "full_guard_13887",
			mode:     "full",
			obsLine:  `T4X2_OBS_MOE {"gguf_fd_closed":true,"gguf_post_boot_read_bytes":0,"pinned_mib":256.00,"cold_pool_mib":6407.00,"hot_bank_mib":11061.00,"guard_mib":13887,"ledger_mib":[13800.50,13799.25],"hot_slots_per_layer":276,"n_moe_layers":40,"sync_counter":8,"meta_split1_syncs":0,"graph_recapture_count":1,"spilled_expert_cpu_fallback_count":0,"hot_eviction_on_miss_count":0,"exposed_h2d_ms":3.125,"host_call_us_per_layer":1.924,"host_call_overhead_pct":1.450,"hits":150000,"misses":50000,"h2d_miss_bytes":50000000,"tg_hits":150000,"tg_misses":50000,"tg_miss_bytes":50000000,"counters_wired":true}`,
			wantLed0: 13800.50, wantLed1: 13799.25,
			wantSync: 8, wantRec: 1, wantExp: 3.125, wantUs: 1.924, wantPct: 1.450,
		},
		{
			name:     "cap20_guard_9600",
			mode:     "cap",
			obsLine:  `T4X2_OBS_MOE {"gguf_fd_closed":true,"gguf_post_boot_read_bytes":0,"pinned_mib":256.00,"cold_pool_mib":14981.00,"hot_bank_mib":6774.00,"guard_mib":9600,"ledger_mib":[9550.00,9550.00],"hot_slots_per_layer":146,"n_moe_layers":40,"sync_counter":3,"meta_split1_syncs":0,"graph_recapture_count":0,"spilled_expert_cpu_fallback_count":0,"hot_eviction_on_miss_count":0,"exposed_h2d_ms":0.000,"host_call_us_per_layer":0.000,"host_call_overhead_pct":0.000,"hits":4096,"misses":0,"h2d_miss_bytes":0,"tg_hits":4096,"tg_misses":0,"tg_miss_bytes":0,"counters_wired":true}`,
			wantLed0: 9550.00, wantLed1: 9550.00,
			wantSync: 3, wantRec: 0, wantExp: 0.0, wantUs: 0.0, wantPct: 0.0,
		},
	}

	for _, tc := range cases {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			pySrc := strings.Replace(fakeFragBackendPy,
				`print('T4X2_OBS_MOE {"phase":"pp","sync_counter":12,"graph_recapture_count":0,"spilled_expert_cpu_fallback_count":0,"hot_eviction_on_miss_count":0,"exposed_h2d_ms":1.5,"gguf_fd_closed":true,"gguf_post_boot_read_bytes":0,"pinned_mib":256.0,"meta_split1_syncs":0,"host_call_overhead_pct":1.0,"host_call_us_per_layer":3.0}', flush=True)`,
				fmt.Sprintf("print(%q, flush=True)", tc.obsLine), 1)
			helper := filepath.Join(t.TempDir(), "fake_cell_backend.py")
			if err := os.WriteFile(helper, []byte(pySrc), 0o644); err != nil {
				t.Fatal(err)
			}
			deps := fragTestDeps(t)
			deps.startBackend = func(_, _ string, argv, env []string, logPath string) (backendProc, error) {
				f, err := os.Create(logPath)
				if err != nil {
					return nil, err
				}
				cmd := exec.Command("python3", append([]string{helper}, argv...)...)
				cmd.Stdout = f
				cmd.Stderr = f
				cmd.Env = env
				if err := cmd.Start(); err != nil {
					_ = f.Close()
					return nil, err
				}
				_ = f.Close()
				return &osBackendProc{cmd: cmd}, nil
			}
			cfg := fragTestConfig()
			cfg.Mode = tc.mode
			cfg.ObsDir = t.TempDir()
			cfg.LaunchB = &vmLaunch{} // Capacity intentionally nil so ledger_mib falls back to T4X2_OBS_MOE.

			frag, err := runQualifyFragment(context.Background(), cfg, deps)
			if err != nil {
				t.Fatalf("fragment: %v", err)
			}
			if frag["counters_wired"] != true {
				t.Fatalf("counters_wired=%v want true", frag["counters_wired"])
			}
			ledger, ok := frag["ledger_mib"].([]any)
			if !ok || len(ledger) != 2 || ledger[0] != tc.wantLed0 || ledger[1] != tc.wantLed1 {
				t.Fatalf("ledger_mib=%v want [%v %v]", frag["ledger_mib"], tc.wantLed0, tc.wantLed1)
			}
			mt := frag["moe_telemetry"].(map[string]any)
			if mt["sync_counter"] != tc.wantSync || mt["graph_recapture_count"] != tc.wantRec ||
				mt["exposed_h2d_ms"] != tc.wantExp || mt["host_call_us_per_layer"] != tc.wantUs ||
				mt["host_call_overhead_pct"] != tc.wantPct || mt["counters_wired"] != true {
				t.Fatalf("moe_telemetry=%+v", mt)
			}
		})
	}
}
