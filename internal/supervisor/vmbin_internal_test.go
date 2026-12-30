package supervisor

import (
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

	// With a staged vm binary, reuse additionally requires it executable.
	cfg.vmBinRemote = "/tmp/kgrun/bin/kgrun-vm-deadbeef"
	s = preambleScript(cfg, p, eng)
	if !strings.Contains(s, `[ -x '/tmp/kgrun/bin/kgrun-vm-deadbeef' ]`) {
		t.Fatalf("preamble missing vm-bin reuse condition:\n%s", s)
	}

	// Force skips the reuse check entirely.
	cfg.Force = true
	if s = preambleScript(cfg, p, eng); strings.Contains(s, reusedMarker) {
		t.Fatalf("Force preamble must not contain reuse marker:\n%s", s)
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
