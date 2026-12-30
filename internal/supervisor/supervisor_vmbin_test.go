package supervisor_test

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// supervisor.sh must prefer "$KGRUN_VM_BIN" prewarm / health-check when the
// staged binary is configured, and never fall through to prewarm.py then.
func TestSupervisorShPrefersVMBinPrewarmAndHealth(t *testing.T) {
	env := newLocalSupervisorEnv(t)
	orderFile := filepath.Join(env.remoteDir, "order.log")
	engineBody := []byte("#!/usr/bin/env bash\necho engine >> '" + orderFile + "'\ntrap 'exit 0' TERM INT\nwhile true; do sleep 0.1; done\n")
	markerPy := "open(" + strconv.Quote(orderFile) + ", 'a').write('prewarm-py\\n')\n"
	if err := os.WriteFile(filepath.Join(env.remoteDir, "prewarm.py"), []byte(markerPy), 0o644); err != nil {
		t.Fatal(err)
	}
	stageLocalInputs(t, env, 0o666, engineBody, "")

	vmPath := filepath.Join(env.remoteDir, "bin", "kgrun-vm-fake")
	vmScript := "#!/usr/bin/env bash\ncase \"$1\" in\n  prewarm) echo prewarm >> '" + orderFile + "' ;;\n  health-check) echo health >> '" + orderFile + "' ;;\nesac\nexit 0\n"
	if err := os.MkdirAll(filepath.Dir(vmPath), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(vmPath, []byte(vmScript), 0o755); err != nil {
		t.Fatal(err)
	}
	planEnvPath := filepath.Join(env.remoteDir, "plan.env")
	f, err := os.OpenFile(planEnvPath, os.O_APPEND|os.O_WRONLY, 0600)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.WriteString("\nKGRUN_VM_BIN='" + vmPath + "'\n"); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}

	out, err := runLocalSupervisor(t, env)
	if err != nil {
		t.Fatalf("supervisor vm-bin start failed: %v\n%s", err, out)
	}
	bs := readLocalBootState(t, env.remoteDir)
	t.Cleanup(func() { killBootProcesses(bs) })
	if bs.State != "READY" {
		t.Fatalf("expected READY, got %+v", bs)
	}
	ord, err := os.ReadFile(orderFile)
	if err != nil || strings.TrimSpace(string(ord)) != "prewarm\nengine\nhealth" {
		t.Fatalf("expected vm-bin prewarm before engine + vm health-check, got %q (err=%v)", string(ord), err)
	}
}
