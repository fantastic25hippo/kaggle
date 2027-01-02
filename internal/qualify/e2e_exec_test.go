package qualify_test

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/qualify"
)

// TestHelperQualifyVM acts as a fake `kgrun-vm qualify-vm` subprocess when
// KGRUN_TEST_QUALIFY_HELPER is set.
func TestHelperQualifyVM(t *testing.T) {
	mode := os.Getenv("KGRUN_TEST_QUALIFY_HELPER")
	if mode == "" {
		return
	}
	// Verify the subcommand arg passed by ExecQualifyVMRunner.
	var args []string
	for i, a := range os.Args {
		if a == "--" {
			args = os.Args[i+1:]
			break
		}
	}
	if len(args) != 1 || args[0] != "qualify-vm" {
		fmt.Fprintf(os.Stderr, "unexpected args: %v\n", args)
		os.Exit(99)
	}
	raw, err := io.ReadAll(os.Stdin)
	if err != nil {
		fmt.Fprintf(os.Stderr, "read stdin: %v\n", err)
		os.Exit(98)
	}
	var req qualify.QualifyVMRequest
	if err := json.Unmarshal(raw, &req); err != nil {
		fmt.Fprintf(os.Stderr, "decode request: %v\n", err)
		os.Exit(97)
	}

	switch mode {
	case "clean":
		_ = json.NewEncoder(os.Stdout).Encode(map[string]any{
			"echo_model": req.Model,
			"echo_mode":  req.Mode,
			"ok":         true,
		})
	case "noisy":
		fmt.Println("INFO starting qualify-vm harness")
		fmt.Println("WARN ignoring non-json {broken line")
		_ = json.NewEncoder(os.Stdout).Encode(map[string]any{
			"echo_model": req.Model,
			"noisy":      true,
		})
	case "no_json":
		fmt.Println("plain text output without any json object")
	case "nonzero":
		fmt.Fprintln(os.Stderr, "simulated qualify-vm failure")
		os.Exit(17)
	case "bench_fallback":
		frag := passingFragment(750.0)
		// Omit throughput so mergeReceiptFragment computes it via benchThroughput.
		delete(frag, "throughput")
		frag["benchmark"] = map[string]any{
			"pass":     true,
			"failures": []any{},
			"cases": map[string]any{
				"tg_n128": map[string]any{
					"summary": map[string]any{
						"B": map[string]any{"median_tok_s": 82.5},
					},
				},
				"pp_m256": map[string]any{
					"summary": map[string]any{
						"B": map[string]any{"median_tok_s": 360.0},
					},
				},
				"pp_m1024": map[string]any{
					"summary": map[string]any{
						"B": map[string]any{"median_tok_s": 780.0},
					},
				},
			},
		}
		_ = json.NewEncoder(os.Stdout).Encode(frag)
	default:
		fmt.Fprintf(os.Stderr, "unknown helper mode %q\n", mode)
		os.Exit(96)
	}
	os.Exit(0)
}

func writeQualifyHelperScript(t *testing.T, mode string) string {
	t.Helper()
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	scriptPath := filepath.Join(t.TempDir(), "kgrun-vm")
	content := fmt.Sprintf("#!/bin/sh\nKGRUN_TEST_QUALIFY_HELPER=%q exec %q -test.run='^TestHelperQualifyVM$' -- \"$@\"\n", mode, exe)
	if err := os.WriteFile(scriptPath, []byte(content), 0o755); err != nil {
		t.Fatal(err)
	}
	return scriptPath
}

func TestExecQualifyVMRunnerSubprocess(t *testing.T) {
	req := qualify.QualifyVMRequest{Model: "nemochonk", Mode: "full"}

	t.Run("clean_json", func(t *testing.T) {
		bin := writeQualifyHelperScript(t, "clean")
		got, err := qualify.ExecQualifyVMRunner(context.Background(), bin, req)
		if err != nil {
			t.Fatalf("ExecQualifyVMRunner clean: %v", err)
		}
		if got["echo_model"] != "nemochonk" || got["ok"] != true {
			t.Fatalf("unexpected fragment: %+v", got)
		}
	})

	t.Run("stdout_log_noise_fallback", func(t *testing.T) {
		bin := writeQualifyHelperScript(t, "noisy")
		got, err := qualify.ExecQualifyVMRunner(context.Background(), bin, req)
		if err != nil {
			t.Fatalf("ExecQualifyVMRunner noisy: %v", err)
		}
		if got["noisy"] != true || got["echo_model"] != "nemochonk" {
			t.Fatalf("unexpected noisy fragment: %+v", got)
		}
	})

	t.Run("no_json_on_stdout", func(t *testing.T) {
		bin := writeQualifyHelperScript(t, "no_json")
		_, err := qualify.ExecQualifyVMRunner(context.Background(), bin, req)
		if err == nil || !strings.Contains(err.Error(), "no JSON object on stdout") {
			t.Fatalf("expected no JSON error, got %v", err)
		}
	})

	t.Run("nonzero_exit_error", func(t *testing.T) {
		bin := writeQualifyHelperScript(t, "nonzero")
		_, err := qualify.ExecQualifyVMRunner(context.Background(), bin, req)
		if err == nil || !strings.Contains(err.Error(), "exited 17") || !strings.Contains(err.Error(), "simulated qualify-vm failure") {
			t.Fatalf("expected exit 17 stderr error, got %v", err)
		}
	})

	t.Run("env_KGRUN_VM_BIN_fallback", func(t *testing.T) {
		bin := writeQualifyHelperScript(t, "clean")
		t.Setenv("KGRUN_VM_BIN", bin)
		got, err := qualify.ExecQualifyVMRunner(context.Background(), "", req)
		if err != nil {
			t.Fatalf("ExecQualifyVMRunner via KGRUN_VM_BIN: %v", err)
		}
		if got["echo_model"] != "nemochonk" {
			t.Fatalf("unexpected fragment: %+v", got)
		}
	})
}

func TestRunE2EViaExecQualifyVMRunnerAndBenchThroughputFallback(t *testing.T) {
	for _, mode := range []string{"full", "cap"} {
		t.Run(mode, func(t *testing.T) {
			bin := writeQualifyHelperScript(t, "bench_fallback")
			o := liveOpts(t)
			o.Mode = mode
			o.VMBinPath = bin
			o.TGTokens = []int{64, 128}
			o.PPLengths = []int{256, 1024}

			// Pass nil vm so RunE2E invokes ExecQualifyVMRunner(ctx, o.VMBinPath, req).
			receipt, code, err := qualify.RunE2E(context.Background(), o, nil)
			if err != nil {
				t.Fatalf("RunE2E(%s): %v", mode, err)
			}
			if mode == "full" && (code != 0 || receipt["ok"] != true) {
				t.Fatalf("full mode expected ok receipt, got code=%d ok=%v reasons=%v", code, receipt["ok"], receipt["failure_reasons"])
			}
			tp, ok := receipt["throughput"].(map[string]any)
			if !ok {
				t.Fatalf("missing throughput map: %T", receipt["throughput"])
			}
			if tp["decode_tok_s"] != 82.5 || tp["pp256_tok_s"] != 360.0 || tp["pp1024_tok_s"] != 780.0 {
				t.Fatalf("unexpected benchThroughput output: %+v", tp)
			}
			if mode == "full" && (tp["full_decode_tok_s"] != 82.5 || tp["cap20_decode_tok_s"] != nil) {
				t.Fatalf("full mode throughput fields mismatch: %+v", tp)
			}
			if mode == "cap" && (tp["cap20_decode_tok_s"] != 82.5 || tp["full_decode_tok_s"] != nil) {
				t.Fatalf("cap mode throughput fields mismatch: %+v", tp)
			}
		})
	}
}
