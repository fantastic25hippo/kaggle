package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestResolveAgentsPath(t *testing.T) {
	p, err := ResolveAgentsPath(SyncAgentsOptions{File: "/tmp/custom/AGENTS.md"})
	if err != nil || p != "/tmp/custom/AGENTS.md" {
		t.Fatalf("explicit file: got (%q, %v)", p, err)
	}
	p, err = ResolveAgentsPath(SyncAgentsOptions{XDGConfigHome: "/tmp/xdg"})
	if err != nil || p != filepath.Join("/tmp/xdg", "opencode", "AGENTS.md") {
		t.Fatalf("xdg path: got (%q, %v)", p, err)
	}
	t.Setenv("XDG_CONFIG_HOME", "")
	p, err = ResolveAgentsPath(SyncAgentsOptions{HomeDir: "/tmp/home"})
	if err != nil || p != filepath.Join("/tmp/home", ".config", "opencode", "AGENTS.md") {
		t.Fatalf("home path: got (%q, %v)", p, err)
	}
}

func TestSyncAgentsLifecycleAndIdempotency(t *testing.T) {
	dir := t.TempDir()
	target := filepath.Join(dir, "opencode", "AGENTS.md")
	fixedNow := func() time.Time { return time.Date(2027, 1, 2, 3, 4, 5, 0, time.UTC) }

	// 1. PrintOnly does not create target.
	res, err := SyncAgents(SyncAgentsOptions{File: target, PrintOnly: true})
	if err != nil {
		t.Fatalf("print-only: %v", err)
	}
	if !strings.Contains(res.RuleBlock, AgentsRuleStartSentinel) || !strings.Contains(res.RuleBlock, AgentsRuleEndSentinel) {
		t.Fatalf("print-only missing sentinels: %q", res.RuleBlock)
	}
	if _, err := os.Stat(target); !os.IsNotExist(err) {
		t.Fatalf("print-only created file")
	}

	// 2. DryRun does not create target.
	res, err = SyncAgents(SyncAgentsOptions{File: target, DryRun: true})
	if err != nil || res.Status != "dry-run" {
		t.Fatalf("dry-run: res=%+v err=%v", res, err)
	}
	if _, err := os.Stat(target); !os.IsNotExist(err) {
		t.Fatalf("dry-run created file")
	}

	// 3. Create new file: no backup created.
	res, err = SyncAgents(SyncAgentsOptions{File: target, Now: fixedNow})
	if err != nil || res.Status != "created" {
		t.Fatalf("create: res=%+v err=%v", res, err)
	}
	if baks, _ := filepath.Glob(target + ".bak.*"); len(baks) != 0 {
		t.Fatalf("unexpected backup on fresh create: %v", baks)
	}

	// 4. Repeat run is idempotent: up-to-date, no backup.
	res, err = SyncAgents(SyncAgentsOptions{File: target, Now: fixedNow})
	if err != nil || res.Status != "up-to-date" {
		t.Fatalf("repeat: res=%+v err=%v", res, err)
	}
	if baks, _ := filepath.Glob(target + ".bak.*"); len(baks) != 0 {
		t.Fatalf("unexpected backup on idempotent run: %v", baks)
	}

	// 5. Existing user content outside sentinels is preserved and backup is created on update.
	userBefore := "# My Global Rules\n\nKeep everything above.\n\n" + AgentsRuleStartSentinel + "\nold rule\n" + AgentsRuleEndSentinel + "\n\nKeep everything below.\n"
	if err := os.WriteFile(target, []byte(userBefore), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(target, 0o644); err != nil {
		t.Fatal(err)
	}
	res, err = SyncAgents(SyncAgentsOptions{File: target, Now: fixedNow})
	if err != nil || res.Status != "updated" {
		t.Fatalf("update: res=%+v err=%v", res, err)
	}
	gotBytes, err := os.ReadFile(target)
	if err != nil {
		t.Fatal(err)
	}
	got := string(gotBytes)
	if !strings.Contains(got, "Keep everything above.") || !strings.Contains(got, "Keep everything below.") {
		t.Fatalf("surrounding user text lost:\n%s", got)
	}
	if strings.Contains(got, "old rule") || !strings.Contains(got, AgentsRuleBlock()) {
		t.Fatalf("rule block not updated:\n%s", got)
	}
	baks, _ := filepath.Glob(target + ".bak.*")
	if len(baks) != 1 {
		t.Fatalf("expected 1 backup after update, got %v", baks)
	}
	bakBytes, err := os.ReadFile(baks[0])
	if err != nil || string(bakBytes) != userBefore {
		t.Fatalf("backup mismatch: err=%v got=%q", err, string(bakBytes))
	}
	info, err := os.Stat(target)
	if err != nil || info.Mode().Perm() != 0o644 {
		t.Fatalf("expected preserved mode 0644, got err=%v mode=%o", err, info.Mode().Perm())
	}

	// 6. Repeat run after update is idempotent and does not create a second backup.
	res, err = SyncAgents(SyncAgentsOptions{File: target, Now: fixedNow})
	if err != nil || res.Status != "up-to-date" {
		t.Fatalf("post-update repeat: res=%+v err=%v", res, err)
	}
	if baks2, _ := filepath.Glob(target + ".bak.*"); len(baks2) != 1 {
		t.Fatalf("expected still 1 backup, got %v", baks2)
	}
}

func TestSyncAgentsAppendsToExistingUserFile(t *testing.T) {
	target := filepath.Join(t.TempDir(), "AGENTS.md")
	orig := "# Personal Rules\n\n- Always run tests.\n"
	if err := os.WriteFile(target, []byte(orig), 0o600); err != nil {
		t.Fatal(err)
	}
	res, err := SyncAgents(SyncAgentsOptions{File: target})
	if err != nil || res.Status != "updated" {
		t.Fatalf("append update: res=%+v err=%v", res, err)
	}
	gotBytes, err := os.ReadFile(target)
	if err != nil {
		t.Fatal(err)
	}
	got := string(gotBytes)
	if !strings.HasPrefix(got, orig+"\n"+AgentsRuleStartSentinel) {
		t.Fatalf("expected original content preserved before appended block:\n%s", got)
	}
}

func TestSyncAgentsRejectsMalformedSentinelsAndSymlinks(t *testing.T) {
	dir := t.TempDir()

	bad := filepath.Join(dir, "bad.md")
	if err := os.WriteFile(bad, []byte(AgentsRuleStartSentinel+"\nmissing end\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := SyncAgents(SyncAgentsOptions{File: bad}); err == nil || !strings.Contains(err.Error(), "malformed") {
		t.Fatalf("expected malformed sentinel error, got %v", err)
	}

	realFile := filepath.Join(dir, "real.md")
	if err := os.WriteFile(realFile, []byte("# real\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	sym := filepath.Join(dir, "sym.md")
	if err := os.Symlink(realFile, sym); err != nil {
		t.Fatal(err)
	}
	if _, err := SyncAgents(SyncAgentsOptions{File: sym}); err == nil || !strings.Contains(err.Error(), "symlink") {
		t.Fatalf("expected symlink rejection error, got %v", err)
	}
}
