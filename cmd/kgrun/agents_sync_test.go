package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/config"
)

func TestRunAgentsSyncCLI(t *testing.T) {
	target := filepath.Join(t.TempDir(), "opencode", "AGENTS.md")

	// --print-only prints sentinel block and writes nothing.
	code, out, errOut, logOut := runKgrunCapturedStreams(t, []string{"kgrun", "agents", "sync", "--file", target, "--print-only"})
	if code != 0 || errOut != "" || logOut != "" {
		t.Fatalf("print-only failed: code=%d err=%q log=%q", code, errOut, logOut)
	}
	if !strings.Contains(out, config.AgentsRuleStartSentinel) || !strings.Contains(out, config.AgentsRuleEndSentinel) {
		t.Fatalf("print-only output missing sentinels:\n%s", out)
	}
	if _, err := os.Stat(target); !os.IsNotExist(err) {
		t.Fatal("print-only wrote file")
	}

	// --dry-run reports planned update and writes nothing.
	code, out, _, logOut = runKgrunCapturedStreams(t, []string{"kgrun", "agents", "sync", "--file", target, "--dry-run"})
	if code != 0 || logOut != "" || !strings.Contains(out, "would update") {
		t.Fatalf("dry-run failed: code=%d out=%q log=%q", code, out, logOut)
	}
	if _, err := os.Stat(target); !os.IsNotExist(err) {
		t.Fatal("dry-run wrote file")
	}

	// First sync creates file.
	code, out, _, logOut = runKgrunCapturedStreams(t, []string{"kgrun", "agents", "sync", "--file", target})
	if code != 0 || logOut != "" || !strings.Contains(out, "created") {
		t.Fatalf("create failed: code=%d out=%q log=%q", code, out, logOut)
	}

	// Second sync is up-to-date.
	code, out, _, logOut = runKgrunCapturedStreams(t, []string{"kgrun", "agents", "sync", "--file", target})
	if code != 0 || logOut != "" || !strings.Contains(out, "already up to date") {
		t.Fatalf("repeat failed: code=%d out=%q log=%q", code, out, logOut)
	}

	// Empty --file= rejected with code 2.
	code, _, _, logOut = runKgrunCapturedStreams(t, []string{"kgrun", "agents", "sync", "--file="})
	if code != 2 || !strings.Contains(logOut, "--file requires a path") {
		t.Fatalf("empty --file=: code=%d log=%q", code, logOut)
	}

	// Unknown subcommand rejected with code 2.
	code, _, _, _ = runKgrunCapturedStreams(t, []string{"kgrun", "agents", "bogus"})
	if code != 2 {
		t.Fatalf("agents bogus exited %d, want 2", code)
	}
}
