package tests

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

const (
	t3RuleStartMarker = "<!-- kgrun-kaggle-rule:start -->"
	t3RuleEndMarker   = "<!-- kgrun-kaggle-rule:end -->"
)

func installT3RuleScriptPath(t *testing.T) string {
	t.Helper()
	return filepath.Join(repoRoot(t), "scripts", "install-t3-rule.sh")
}

func TestInstallT3RuleStatic(t *testing.T) {
	script := installT3RuleScriptPath(t)

	info, err := os.Stat(script)
	if err != nil {
		t.Fatalf("stat script %s: %v", script, err)
	}
	if info.Mode()&0o111 == 0 {
		t.Fatalf("script %s is not executable: mode %v", script, info.Mode())
	}

	if out, err := exec.Command("bash", "-n", script).CombinedOutput(); err != nil {
		t.Fatalf("bash -n %s failed: %v\n%s", script, err, string(out))
	}

	data, err := os.ReadFile(script)
	if err != nil {
		t.Fatalf("read script: %v", err)
	}
	content := string(data)

	if strings.Contains(strings.ToLower(content), "python") {
		t.Fatalf("script must not contain any python reference")
	}
	if strings.Contains(content, "settings.json") {
		t.Fatalf("script must never touch or reference settings.json")
	}
	if strings.Contains(content, "opencode.jsonc") {
		t.Fatalf("script must never touch or reference opencode.jsonc")
	}
	if !strings.Contains(content, t3RuleStartMarker) || !strings.Contains(content, t3RuleEndMarker) {
		t.Fatalf("script must contain sentinel markers %q and %q", t3RuleStartMarker, t3RuleEndMarker)
	}
}

func TestInstallT3RuleFreshAndIdempotent(t *testing.T) {
	script := installT3RuleScriptPath(t)

	t.Run("fresh_missing_parent_dir", func(t *testing.T) {
		dir := filepath.Join(t.TempDir(), "nested", "opencode")
		ruleFile := filepath.Join(dir, "AGENTS.md")

		out, err := runInstallScript(t, script, []string{"--rule-file", ruleFile})
		if err != nil {
			t.Fatalf("install fresh failed: %v\n%s", err, out)
		}

		info, err := os.Stat(ruleFile)
		if err != nil {
			t.Fatalf("stat created AGENTS.md: %v", err)
		}
		if info.Mode().Perm() != 0o644 {
			t.Fatalf("expected mode 0644 on fresh create, got %04o", info.Mode().Perm())
		}

		raw, err := os.ReadFile(ruleFile)
		if err != nil {
			t.Fatalf("read created AGENTS.md: %v", err)
		}
		text := string(raw)
		for _, want := range []string{
			t3RuleStartMarker,
			t3RuleEndMarker,
			"kgrun up --from-clipboard",
			"kgrun up",
			`orchestrator_capabilities({ refresh: true })`,
			"delegate_task",
			`providerInstanceId: "pi"`,
			`model: "kaggle/mellum"`,
			`model: "kaggle/<id>"`,
			`thinking: "off"`,
			"t3_thread_send",
			"pi --provider kaggle --model mellum --no-session",
			"pi --provider kaggle --model <id> --no-session",
			"Outside T3 Code",
			"127.0.0.1:18080",
			"64K",
			"65536",
			"f16",
			"q8_0",
			"kaggle/models.json",
			"install-pi-provider.sh",
			"--model <id> --ctx <n_ctx>",
			"kgrun up --from-clipboard --model <id> --ctx <n_ctx>",
			"503",
		} {
			if !strings.Contains(text, want) {
				t.Fatalf("created AGENTS.md missing %q:\n%s", want, text)
			}
		}

		if strings.Count(text, t3RuleStartMarker) != 1 || strings.Count(text, t3RuleEndMarker) != 1 {
			t.Fatalf("expected exactly 1 sentinel pair, got:\n%s", text)
		}

		if _, err := os.Stat(filepath.Join(dir, "settings.json")); !os.IsNotExist(err) {
			t.Fatalf("settings.json must not be created")
		}
		if _, err := os.Stat(filepath.Join(dir, "opencode.jsonc")); !os.IsNotExist(err) {
			t.Fatalf("opencode.jsonc must not be created")
		}

		baks, _ := filepath.Glob(ruleFile + ".bak.*")
		if len(baks) != 0 {
			t.Fatalf("expected 0 backup files on fresh create, got %v", baks)
		}
	})

	t.Run("existing_preserve_backup_mode_and_idempotent", func(t *testing.T) {
		dir := t.TempDir()
		ruleFile := filepath.Join(dir, "AGENTS.md")
		existing := "# Global Rules\n\nKeep this line verbatim.\n"
		if err := os.WriteFile(ruleFile, []byte(existing), 0o600); err != nil {
			t.Fatalf("write existing AGENTS.md: %v", err)
		}

		out1, err := runInstallScript(t, script, nil, "KGRUN_T3_RULE_FILE="+ruleFile)
		if err != nil {
			t.Fatalf("install merge failed: %v\n%s", err, out1)
		}

		info1, err := os.Stat(ruleFile)
		if err != nil {
			t.Fatalf("stat updated AGENTS.md: %v", err)
		}
		if info1.Mode().Perm() != 0o600 {
			t.Fatalf("expected preserved mode 0600, got %04o", info1.Mode().Perm())
		}

		after1, err := os.ReadFile(ruleFile)
		if err != nil {
			t.Fatalf("read updated AGENTS.md: %v", err)
		}
		text1 := string(after1)
		if !strings.HasPrefix(text1, existing) {
			t.Fatalf("existing content was not preserved verbatim:\ngot:\n%s", text1)
		}
		if strings.Count(text1, t3RuleStartMarker) != 1 || strings.Count(text1, t3RuleEndMarker) != 1 {
			t.Fatalf("expected exactly 1 sentinel pair after merge:\n%s", text1)
		}

		baks1, err := filepath.Glob(ruleFile + ".bak.*")
		if err != nil || len(baks1) != 1 {
			t.Fatalf("expected exactly 1 backup file after merge, got %v (err=%v)", baks1, err)
		}
		bakBytes, err := os.ReadFile(baks1[0])
		if err != nil {
			t.Fatalf("read backup file: %v", err)
		}
		if string(bakBytes) != existing {
			t.Fatalf("backup content mismatch: got %q, want %q", string(bakBytes), existing)
		}

		// Second run must be idempotent: rc=0, byte-for-byte identical, no extra .bak
		out2, err := runInstallScript(t, script, []string{"--rule-file", ruleFile})
		if err != nil {
			t.Fatalf("idempotent second run failed: %v\n%s", err, out2)
		}
		after2, err := os.ReadFile(ruleFile)
		if err != nil {
			t.Fatalf("read AGENTS.md after second run: %v", err)
		}
		if !bytes.Equal(after1, after2) {
			t.Fatalf("second run modified AGENTS.md:\nbefore:\n%s\nafter:\n%s", string(after1), string(after2))
		}
		baks2, err := filepath.Glob(ruleFile + ".bak.*")
		if err != nil || len(baks2) != 1 {
			t.Fatalf("expected still 1 backup file after idempotent run, got %v (err=%v)", baks2, err)
		}
	})

	t.Run("update_modified_block_preserves_surrounding", func(t *testing.T) {
		dir := t.TempDir()
		ruleFile := filepath.Join(dir, "AGENTS.md")
		prefix := "# Top Section\nDo not touch above.\n\n"
		staleBlock := t3RuleStartMarker + "\nOLD STALE RULE CONTENT\n" + t3RuleEndMarker
		suffix := "\n\n# Bottom Section\nDo not touch below.\n"
		initial := prefix + staleBlock + suffix
		if err := os.WriteFile(ruleFile, []byte(initial), 0o640); err != nil {
			t.Fatalf("write initial AGENTS.md: %v", err)
		}

		out, err := runInstallScript(t, script, []string{"--rule-file=" + ruleFile})
		if err != nil {
			t.Fatalf("update modified block failed: %v\n%s", err, out)
		}

		info, err := os.Stat(ruleFile)
		if err != nil {
			t.Fatalf("stat AGENTS.md: %v", err)
		}
		if info.Mode().Perm() != 0o640 {
			t.Fatalf("expected preserved mode 0640, got %04o", info.Mode().Perm())
		}

		after, err := os.ReadFile(ruleFile)
		if err != nil {
			t.Fatalf("read updated AGENTS.md: %v", err)
		}
		text := string(after)
		if !strings.HasPrefix(text, prefix) {
			t.Fatalf("prefix before sentinel was not preserved:\n%s", text)
		}
		if !strings.HasSuffix(text, suffix) {
			t.Fatalf("suffix after sentinel was not preserved:\n%s", text)
		}
		if strings.Contains(text, "OLD STALE RULE CONTENT") {
			t.Fatalf("stale block content was not replaced:\n%s", text)
		}
		if !strings.Contains(text, "kgrun up --from-clipboard") || !strings.Contains(text, "delegate_task") || !strings.Contains(text, "t3_thread_send") || !strings.Contains(text, "kaggle/models.json") || !strings.Contains(text, "install-pi-provider.sh") {
			t.Fatalf("updated block missing canonical content:\n%s", text)
		}
		if strings.Count(text, t3RuleStartMarker) != 1 || strings.Count(text, t3RuleEndMarker) != 1 {
			t.Fatalf("expected exactly 1 sentinel pair after update:\n%s", text)
		}

		baks, err := filepath.Glob(ruleFile + ".bak.*")
		if err != nil || len(baks) != 1 {
			t.Fatalf("expected exactly 1 backup file after update, got %v (err=%v)", baks, err)
		}
	})

	t.Run("help_and_directory_error", func(t *testing.T) {
		out, err := runInstallScript(t, script, []string{"--help"})
		if err != nil {
			t.Fatalf("--help failed: %v\n%s", err, out)
		}
		if !strings.Contains(strings.ToLower(out), "usage") {
			t.Fatalf("--help output missing usage:\n%s", out)
		}

		dir := t.TempDir()
		_, err = runInstallScript(t, script, []string{"--rule-file", dir})
		if err == nil {
			t.Fatalf("expected non-zero exit when target is a directory")
		}
	})
}
