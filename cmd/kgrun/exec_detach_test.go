package main

import "testing"

func TestRunExecDetachFlagValidation(t *testing.T) {
	// --remote-timeout must be > 0 with --detach; rejected at parse time,
	// before any secret load or kernel contact.
	if ec := runExec(nil, []string{"--detach", "--remote-timeout", "0", "echo", "hi"}); ec != 2 {
		t.Fatalf("--remote-timeout 0 ec=%d want 2", ec)
	}
	if ec := runExec(nil, []string{"--detach", "--bogus-flag", "echo", "hi"}); ec != 2 {
		t.Fatalf("unknown flag ec=%d want 2", ec)
	}
}
