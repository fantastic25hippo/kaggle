package qualify

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"strings"
	"testing"
	"time"
)

func decodeJWSShellScript(code string) string {
	const prefix = "base64.b64decode('"
	i := strings.Index(code, prefix)
	if i < 0 {
		return code
	}
	rest := code[i+len(prefix):]
	j := strings.Index(rest, "'")
	if j < 0 {
		return code
	}
	raw, err := base64.StdEncoding.DecodeString(rest[:j])
	if err != nil {
		return code
	}
	return string(raw)
}

func TestExecQualifyVMRunnerOverJWSSuccess(t *testing.T) {
	var seenCmd string
	jc, kid := newVerifyTestJWS(t, func(code string) (string, string, time.Duration) {
		seenCmd = decodeJWSShellScript(code)
		frag := map[string]any{
			"p2p_matrix":     true,
			"counters_wired": true,
			"pinned_mib":     128.0,
		}
		raw, _ := json.Marshal(frag)
		return string(raw) + "\n", "", 0
	})

	frag, err := ExecQualifyVMRunner(context.Background(), jc, kid, "", QualifyVMRequest{
		Model:        "test-model",
		Mode:         "full",
		PhaseProfile: "phase3",
	})
	if err != nil {
		t.Fatalf("ExecQualifyVMRunner over JWS: %v", err)
	}
	if !strings.Contains(seenCmd, "qualify-vm") || !strings.Contains(seenCmd, "/tmp/kgrun/bin/kgrun-vm-*") {
		t.Fatalf("expected staged kgrun-vm qualify-vm command, got: %s", seenCmd)
	}
	if frag["p2p_matrix"] != true || frag["counters_wired"] != true {
		t.Fatalf("unexpected fragment: %v", frag)
	}
}

func TestExecQualifyVMRunnerOverJWSUnstagedFailsClosed(t *testing.T) {
	jc, kid := newVerifyTestJWS(t, func(_ string) (string, string, time.Duration) {
		return "", "kgrun-vm not staged on VM\n", 0
	})

	_, err := ExecQualifyVMRunner(context.Background(), jc, kid, "/tmp/kgrun/bin/kgrun-vm-missing", QualifyVMRequest{
		Model: "test-model",
	})
	if err == nil {
		t.Fatal("expected fail-closed error when kgrun-vm is unstaged on VM")
	}
}
