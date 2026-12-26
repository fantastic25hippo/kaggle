package tests

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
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
	t.Parallel()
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
	for _, banned := range []string{"mellum", "qwen3.6", "qwen", "--split-mode layer"} {
		if strings.Contains(strings.ToLower(content), banned) {
			t.Fatalf("script must be model-agnostic and not contain %q", banned)
		}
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

func TestInstallT3RuleExplicitCwdAndReadOnlyOptMem(t *testing.T) {
	t.Parallel()
	script := installT3RuleScriptPath(t)

	t.Run("rendered_rule_contracts", func(t *testing.T) {
		t.Parallel()
		dir := filepath.Join(t.TempDir(), "opencode")
		ruleFile := filepath.Join(dir, "AGENTS.md")

		if out, err := runInstallScript(t, script, []string{"--rule-file", ruleFile}); err != nil {
			t.Fatalf("install fresh failed: %v\n%s", err, out)
		}
		raw, err := os.ReadFile(ruleFile)
		if err != nil {
			t.Fatalf("read created AGENTS.md: %v", err)
		}
		text := string(raw)

		// Save-URL and $XDG_RUNTIME_DIR/kgrun.url fallback contract.
		for _, want := range []string{
			"kgrun save-url",
			"$XDG_RUNTIME_DIR/kgrun.url",
			"0600",
			"KGRUN_URL_FILE",
			"never `/tmp` or `$HOME`",
			"non-URL clipboard text",
		} {
			if !strings.Contains(text, want) {
				t.Fatalf("rendered rule missing save-url/fallback contract %q:\n%s", want, text)
			}
		}

		// Explicit target working directory contract.
		for _, want := range []string{
			"t3_project_list",
			"target.projectId",
			`"No project" thread lands Pi in ` + "`/home/sahil/.t3/scratch`",
			`"start this Kaggle Pi subagent inside`,
			"Working directory (cwd):",
			"verify `pwd` / `cd <TARGET_DIR>`",
			`isolation: "shared"`,
			`cd "$TARGET_DIR" && OPTMEM_RO=1 OPTMEM_SUBAGENT=1 pi --provider kaggle --model <model-id> --thinking off --no-session`,
		} {
			if !strings.Contains(text, want) {
				t.Fatalf("rendered rule missing explicit cwd contract %q:\n%s", want, text)
			}
		}

		// Read-only OptMem contract inside Kaggle-backed Pi subagents.
		for _, want := range []string{
			"OPTMEM_RO=1 OPTMEM_SUBAGENT=1 optmem --read-only --cwd <TARGET_DIR> wake",
			"recall <regex>",
			"zoom <lo-hi>",
			"WAKE.md",
			"NEVER run `optmem note`, `optmem nap`, `optmem sync`, or `optmem forget`",
			"never pass `--help` after a subcommand",
			"Report durable facts back to the parent orchestrator",
			"Preserve existing Pi profile extensions (`colrun-provider.js`), `opendesign`, and all defaults untouched.",
		} {
			if !strings.Contains(text, want) {
				t.Fatalf("rendered rule missing read-only OptMem contract %q:\n%s", want, text)
			}
		}

		for _, banned := range []string{"settings.json", "opencode.jsonc"} {
			if strings.Contains(text, banned) {
				t.Fatalf("rendered rule must not reference %q:\n%s", banned, text)
			}
		}
		if _, err := os.Stat(filepath.Join(dir, "settings.json")); !os.IsNotExist(err) {
			t.Fatalf("settings.json must not be created")
		}
		if _, err := os.Stat(filepath.Join(dir, "opencode.jsonc")); !os.IsNotExist(err) {
			t.Fatalf("opencode.jsonc must not be created")
		}

		// Fresh install has no backup; re-run is idempotent byte-for-byte.
		baksFresh, _ := filepath.Glob(ruleFile + ".bak.*")
		if len(baksFresh) != 0 {
			t.Fatalf("expected 0 backup files on fresh create, got %v", baksFresh)
		}
		if out, err := runInstallScript(t, script, []string{"--rule-file", ruleFile}); err != nil {
			t.Fatalf("idempotent rerun failed: %v\n%s", err, out)
		}
		after, err := os.ReadFile(ruleFile)
		if err != nil {
			t.Fatalf("read AGENTS.md after rerun: %v", err)
		}
		if !bytes.Equal(raw, after) {
			t.Fatalf("idempotent rerun modified AGENTS.md")
		}
		baksAfter, _ := filepath.Glob(ruleFile + ".bak.*")
		if len(baksAfter) != 0 {
			t.Fatalf("expected still 0 backup files after idempotent rerun, got %v", baksAfter)
		}
	})

	t.Run("existing_update_preserves_utc_backup", func(t *testing.T) {
		t.Parallel()
		dir := t.TempDir()
		ruleFile := filepath.Join(dir, "AGENTS.md")
		existing := "# Existing Rules\n\nKeep this line.\n"
		if err := os.WriteFile(ruleFile, []byte(existing), 0o640); err != nil {
			t.Fatalf("write existing AGENTS.md: %v", err)
		}

		out, err := runInstallScript(t, script, []string{"--rule-file", ruleFile})
		if err != nil {
			t.Fatalf("install update failed: %v\n%s", err, out)
		}
		baks, err := filepath.Glob(ruleFile + ".bak.*")
		if err != nil || len(baks) != 1 {
			t.Fatalf("expected 1 backup file, got %v (err=%v)", baks, err)
		}
		utcBackup := regexp.MustCompile(`\.bak\.\d{8}T\d{6}Z$`)
		if !utcBackup.MatchString(baks[0]) {
			t.Fatalf("backup filename is not UTC timestamp format: %s", baks[0])
		}
		bakBytes, err := os.ReadFile(baks[0])
		if err != nil {
			t.Fatalf("read backup: %v", err)
		}
		if string(bakBytes) != existing {
			t.Fatalf("backup content mismatch: got %q, want %q", string(bakBytes), existing)
		}
		info, err := os.Stat(ruleFile)
		if err != nil {
			t.Fatalf("stat rule file: %v", err)
		}
		if info.Mode().Perm() != 0o640 {
			t.Fatalf("expected preserved mode 0640, got %04o", info.Mode().Perm())
		}
	})
}

func TestInstallT3RuleFreshAndIdempotent(t *testing.T) {
	t.Parallel()
	script := installT3RuleScriptPath(t)

	t.Run("fresh_missing_parent_dir", func(t *testing.T) {
		t.Parallel()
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
			"kgrun save-url",
			"$XDG_RUNTIME_DIR/kgrun.url",
			"KGRUN_URL_FILE",
			"kaggle/<model-id>",
			"configs/defaults.json",
			"configs/models/*.json",
			"configs/hardware/*.json",
			"configs/engines/*.json",
			"kgrun up --from-clipboard --model <model-id>",
			"./scripts/install-pi-provider.sh --model <model-id> --ctx <n_ctx>",
			`orchestrator_capabilities({ refresh: true })`,
			"delegate_task",
			`providerInstanceId: "pi"`,
			`model: "kaggle/<model-id>"`,
			`thinking: "off"`,
			"t3_thread_send",
			"pi --provider kaggle --model <model-id> --no-session",
			"Outside T3 Code",
			"127.0.0.1:18080",
			"f16",
			"bf16",
			"q8_0",
			"install-pi-provider.sh",
			"--model <model-id> --ctx <n_ctx>",
			"kgrun up --from-clipboard --model <model-id> --ctx <n_ctx>",
			"503",
			// Explicit cwd contract
			"`cwd`",
			"t3_project_list",
			"target.projectId",
			"/home/sahil/.t3/scratch",
			"Working directory (cwd):",
			`"start this Kaggle Pi subagent inside`,
			`cd "$TARGET_DIR"`,
			`isolation: "shared"`,
			"verify `pwd`",
			"--thinking off",
			// Read-only OptMem contract
			"OPTMEM_RO=1",
			"OPTMEM_SUBAGENT=1",
			"--read-only",
			"optmem --read-only --cwd",
			"wake",
			"recall",
			"status",
			"zoom",
			"WAKE.md",
			"optmem note",
			"optmem nap",
			"optmem sync",
			"optmem forget",
			"colrun-provider.js",
			"opendesign",
		} {
			if !strings.Contains(text, want) {
				t.Fatalf("created AGENTS.md missing %q:\n%s", want, text)
			}
		}

		for _, banned := range []string{"mellum", "qwen3.6", "qwen", "--split-mode layer"} {
			if strings.Contains(strings.ToLower(text), banned) {
				t.Fatalf("created AGENTS.md must be model-agnostic and not contain %q:\n%s", banned, text)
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
		t.Parallel()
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
		t.Parallel()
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
		if !strings.Contains(text, "kgrun up --from-clipboard") || !strings.Contains(text, "kgrun save-url") || !strings.Contains(text, "$XDG_RUNTIME_DIR/kgrun.url") || !strings.Contains(text, "delegate_task") || !strings.Contains(text, "t3_thread_send") || !strings.Contains(text, "configs/models/*.json") || !strings.Contains(text, "install-pi-provider.sh") {
			t.Fatalf("updated block missing canonical content:\n%s", text)
		}
		for _, banned := range []string{"mellum", "qwen3.6", "qwen", "--split-mode layer"} {
			if strings.Contains(strings.ToLower(text), banned) {
				t.Fatalf("created AGENTS.md must be model-agnostic and not contain %q:\n%s", banned, text)
			}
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
		t.Parallel()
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
