package supervisor_test

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/supervisor"
)

// TestNoPrewarmScriptFallback pins the PR-3 live-gate outcome: the
// Python PrewarmScript and the supervisor.sh prewarm.py fallback are
// deleted; prewarm happens only via the staged kgrun-vm binary
// (covered by supervisor_vmbin_test.go). Without kgrun-vm, boot goes
// straight to the engine for both kaggle_input and cache sources.
func TestNoPrewarmScriptFallback(t *testing.T) {
	if strings.Contains(supervisor.Script, "prewarm.py") {
		t.Fatal("supervisor.sh must not reference prewarm.py after PR-3 live gate")
	}
	if !strings.Contains(supervisor.Script, "kgrun-vm") && !strings.Contains(supervisor.Script, "KGRUN_VM_BIN") {
		t.Fatal("supervisor.sh must still invoke kgrun-vm prewarm when staged")
	}

	t.Run("supervisor_serial_kaggle_input_vs_cache", func(t *testing.T) {
		env := newLocalSupervisorEnv(t)
		orderFile := filepath.Join(env.remoteDir, "order.log")
		engineBody := []byte("#!/usr/bin/env bash\necho engine >> '" + orderFile + "'\ntrap 'exit 0' TERM INT\nwhile true; do sleep 0.1; done\n")
		stageLocalInputs(t, env, 0o666, engineBody, "")
		out, err := runLocalSupervisor(t, env)
		if err != nil {
			t.Fatalf("supervisor kaggle_input start failed: %v\n%s", err, out)
		}
		bs := readLocalBootState(t, env.remoteDir)
		t.Cleanup(func() { killBootProcesses(bs) })
		if bs.ModelSource != "kaggle_input" || bs.TimingsMS.Prewarm < 0 {
			t.Fatalf("unexpected kaggle_input boot state: %+v", bs)
		}
		ord, err := os.ReadFile(orderFile)
		if err != nil || strings.TrimSpace(string(ord)) != "engine" {
			t.Fatalf("expected engine only (no prewarm.py fallback), got %q (err=%v)", string(ord), err)
		}

		// Cache model source must also skip prewarm.
		env2 := newLocalSupervisorEnv(t)
		orderFile2 := filepath.Join(env2.remoteDir, "order.log")
		engineBody2 := []byte("#!/usr/bin/env bash\necho engine >> '" + orderFile2 + "'\ntrap 'exit 0' TERM INT\nwhile true; do sleep 0.1; done\n")
		stageLocalInputs(t, env2, 0o666, engineBody2, "")
		modelData := []byte("GGUF-LOCAL-MODEL-DATA")
		if err := os.WriteFile(filepath.Join(env2.remoteDir, "cache", "models", "m.gguf"), modelData, 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.Remove(filepath.Join(env2.inputRoot, "models", "m.gguf")); err != nil {
			t.Fatal(err)
		}
		out2, err := runLocalSupervisor(t, env2)
		if err != nil {
			t.Fatalf("supervisor cache start failed: %v\n%s", err, out2)
		}
		bs2 := readLocalBootState(t, env2.remoteDir)
		t.Cleanup(func() { killBootProcesses(bs2) })
		if bs2.ModelSource != "cache" || bs2.TimingsMS.Prewarm != 0 {
			t.Fatalf("expected cache source with prewarm=0, got %+v", bs2)
		}
		ord2, err := os.ReadFile(orderFile2)
		if err != nil || strings.TrimSpace(string(ord2)) != "engine" {
			t.Fatalf("expected prewarm skipped on cache source, got %q (err=%v)", string(ord2), err)
		}
	})
}
