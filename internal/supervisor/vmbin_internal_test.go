package supervisor

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/plan"
)

func TestPreambleScriptHardenedHealthAndVMReuse(t *testing.T) {
	p := &plan.RunPlan{PlanSHA256: "abc123"}
	eng := config.Engine{Runtime: config.EngineRuntime{HealthPath: "/health"}}
	cfg := StageConfig{EnginePort: 8080}.withDefaults()

	s := preambleScript(cfg, p, eng)
	for _, want := range []string{
		`[ "$hcode" = "200" ]`,
		"json.load",
		"isinstance(d,(dict,list))",
		`[ "$hok" = "1" ]`,
		reusedMarker,
		"http://127.0.0.1:8080/health",
	} {
		if !strings.Contains(s, want) {
			t.Fatalf("preamble missing %q:\n%s", want, s)
		}
	}
	if strings.Contains(s, "curl -fsS") {
		t.Fatalf("preamble must not use bare curl -fsS reuse check:\n%s", s)
	}
	if strings.Contains(s, `rm -rf "$RD/cache"`) {
		t.Fatalf("non-Force preamble must not clear remote cache:\n%s", s)
	}

	// With a staged vm binary, reuse additionally requires it executable.
	cfg.vmBinRemote = "/tmp/kgrun/bin/kgrun-vm-deadbeef"
	s = preambleScript(cfg, p, eng)
	if !strings.Contains(s, `[ -x '/tmp/kgrun/bin/kgrun-vm-deadbeef' ]`) {
		t.Fatalf("preamble missing vm-bin reuse condition:\n%s", s)
	}

	// Force skips the reuse check and clears $RD/cache before recreating $RD/state.
	cfg.Force = true
	s = preambleScript(cfg, p, eng)
	if strings.Contains(s, reusedMarker) {
		t.Fatalf("Force preamble must not contain reuse marker:\n%s", s)
	}
	rmIdx := strings.Index(s, `rm -rf "$RD/cache"`)
	mkdirIdx := strings.Index(s, `mkdir -p "$RD/state"`)
	if rmIdx < 0 || mkdirIdx < 0 || rmIdx > mkdirIdx {
		t.Fatalf("Force preamble must clear $RD/cache before mkdir -p $RD/state:\n%s", s)
	}

	// Execute the Force preamble to verify poisoned cache entries are actually deleted.
	rd := t.TempDir()
	poisonModel := filepath.Join(rd, "cache", "models", "m.gguf")
	poisonEng := filepath.Join(rd, "cache", "engine", "v1", "llama-server")
	for _, f := range []string{poisonModel, poisonEng} {
		if err := os.MkdirAll(filepath.Dir(f), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(f, []byte("POISON"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	cfg.RemoteDir = rd
	cmd := exec.Command("bash", "-c", preambleScript(cfg, p, eng))
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("Force preamble execution failed: %v\n%s", err, out)
	}
	if _, err := os.Stat(filepath.Join(rd, "cache")); !os.IsNotExist(err) {
		t.Fatalf("expected $RD/cache removed on Force=true, stat err=%v", err)
	}
	if fi, err := os.Stat(filepath.Join(rd, "state")); err != nil || !fi.IsDir() {
		t.Fatalf("expected $RD/state directory created, fi=%v err=%v", fi, err)
	}
}

func TestBuildPlanEnvExportsKGRUNVMBin(t *testing.T) {
	p := &plan.RunPlan{PlanSHA256: "abc123", HardwareID: "t4x2", EngineID: "eng-a", EngineVersion: "v1", ModelID: "m-a"}
	eng := config.Engine{Runtime: config.EngineRuntime{HealthPath: "/health"}}
	cfg := StageConfig{}.withDefaults()
	if got := buildPlanEnv(p, eng, config.Model{}, cfg); strings.Contains(got, "KGRUN_VM_BIN") {
		t.Fatalf("unset vm bin must not export KGRUN_VM_BIN:\n%s", got)
	}
	cfg.vmBinRemote = "/tmp/kgrun/bin/kgrun-vm-deadbeef"
	if got := buildPlanEnv(p, eng, config.Model{}, cfg); !strings.Contains(got, "KGRUN_VM_BIN='/tmp/kgrun/bin/kgrun-vm-deadbeef'") {
		t.Fatalf("plan env missing KGRUN_VM_BIN:\n%s", got)
	}
}
