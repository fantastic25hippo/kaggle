package tests

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"testing"
)

var secretOrPIIPatterns = []*regexp.Regexp{
	regexp.MustCompile(`-----BEGIN[^-]*PRIVATE KEY-----`),
	regexp.MustCompile(`\bghp_[A-Za-z0-9]{20,}\b`),
	regexp.MustCompile(`\bgithub_pat_[A-Za-z0-9_]{20,}\b`),
	regexp.MustCompile(`\bAKIA[0-9A-Z]{16}\b`),
	regexp.MustCompile(`\b(KAGGLE_API_KEY|API_KEY|ACCESS_TOKEN|CLIENT_SECRET)\s*[:=]\s*["'][^"'\n]{8,}["']`),
	regexp.MustCompile(`(?i)"(kaggle_api_key|api[_-]?key|access[_-]?token|client[_-]?secret)"\s*[:=]\s*["'][^"'\n]{8,}["']`),
	regexp.MustCompile(`\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]*\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+`),
	regexp.MustCompile(`jupyter-proxy\.kaggle\.net/k/[^"'\s]+`),
	regexp.MustCompile(`/home/[A-Za-z0-9._-]+`),
}

var (
	emailPattern          = regexp.MustCompile(`[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}`)
	placeholderEmailHosts = map[string]bool{
		"example.com":        true,
		"example.org":        true,
		"example.net":        true,
		"example.invalid":    true,
		"noreply.github.com": true,
	}
)

func firstSecretOrPIIViolation(data []byte) (string, string) {
	for _, re := range secretOrPIIPatterns {
		if loc := re.Find(data); loc != nil {
			return string(loc), re.String()
		}
	}
	for _, m := range emailPattern.FindAll(data, -1) {
		addr := string(m)
		if idx := strings.LastIndexByte(addr, '@'); idx >= 0 {
			host := strings.ToLower(addr[idx+1:])
			if placeholderEmailHosts[host] {
				continue
			}
		}
		return addr, "non-placeholder email"
	}
	return "", ""
}

func isTrackedTextLintTarget(rel string) bool {
	base := filepath.Base(rel)
	if strings.HasPrefix(rel, ".git/") || strings.HasSuffix(base, "_test.go") ||
		strings.HasPrefix(base, "test_") && strings.HasSuffix(base, ".cpp") ||
		strings.HasSuffix(base, "_test.cpp") {
		return false
	}
	if base == "Makefile" {
		return true
	}
	switch filepath.Ext(base) {
	case ".md", ".csv", ".json", ".sh", ".go", ".cpp", ".hpp", ".c", ".h", ".cu", ".patch":
		return true
	default:
		return false
	}
}

func trackedFiles(t *testing.T, root string) []string {
	t.Helper()
	cmd := exec.Command("git", "-C", root, "ls-files", "-z")
	out, err := cmd.Output()
	if err == nil {
		var files []string
		for _, entry := range bytes.Split(out, []byte{0}) {
			if len(entry) == 0 {
				continue
			}
			rel := filepath.ToSlash(string(entry))
			if _, statErr := os.Stat(filepath.Join(root, filepath.FromSlash(rel))); statErr == nil {
				files = append(files, rel)
			}
		}
		sort.Strings(files)
		return files
	}
	var files []string
	walkErr := filepath.WalkDir(root, func(path string, d fs.DirEntry, werr error) error {
		if werr != nil {
			return werr
		}
		if d.IsDir() {
			if d.Name() == ".git" || d.Name() == "build" {
				return filepath.SkipDir
			}
			return nil
		}
		rel, rerr := filepath.Rel(root, path)
		if rerr != nil {
			return rerr
		}
		files = append(files, filepath.ToSlash(rel))
		return nil
	})
	if walkErr != nil {
		t.Fatalf("walk tracked files: %v", walkErr)
	}
	sort.Strings(files)
	return files
}

func TestTrackedFilesNoSecretsOrPII(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)
	files := trackedFiles(t, root)
	scanned := 0
	for _, rel := range files {
		if !isTrackedTextLintTarget(rel) {
			continue
		}
		data, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(rel)))
		if err != nil {
			t.Fatalf("read %s: %v", rel, err)
		}
		scanned++
		if match, rule := firstSecretOrPIIViolation(data); match != "" {
			t.Errorf("secret/PII violation in %s: matched %q (%s)", rel, match, rule)
		}
	}
	if scanned == 0 {
		t.Fatal("expected to scan at least one tracked text file")
	}

	// Negative checks: ensure scanner catches synthetic secrets, PII, and personal paths.
	for _, sample := range []string{
		"avoid /home/alice/.cache",
		"contact alice@corp.io",
		"token ghp_1234567890abcdefghij1234",
		"https://jupyter-proxy.kaggle.net/k/123/tok/proxy",
	} {
		if m, _ := firstSecretOrPIIViolation([]byte(sample)); m == "" {
			t.Fatalf("expected secret/PII scanner to reject %q", sample)
		}
	}
	if m, _ := firstSecretOrPIIViolation([]byte("placeholder user@example.com and ~/.t3/scratch")); m != "" {
		t.Fatalf("unexpected secret/PII match on clean placeholder text: %q", m)
	}
}

func loadModelTokens(t *testing.T, root string) []string {
	t.Helper()
	seen := map[string]bool{}
	add := func(tok string) {
		tok = strings.ToLower(strings.TrimSpace(tok))
		if tok != "" {
			seen[tok] = true
		}
	}
	for _, fam := range []string{"nemochonk", "qwen3.6", "qwen36", "muse-glimmer", "mellum"} {
		add(fam)
	}
	modelsDir := filepath.Join(root, "configs", "models")
	err := filepath.WalkDir(modelsDir, func(path string, d fs.DirEntry, werr error) error {
		if werr != nil || d.IsDir() || !strings.HasSuffix(path, ".json") {
			return werr
		}
		raw, rerr := os.ReadFile(path)
		if rerr != nil {
			return rerr
		}
		var cfg struct {
			ID string `json:"id"`
		}
		if jerr := json.Unmarshal(raw, &cfg); jerr != nil {
			return fmt.Errorf("parse %s: %w", path, jerr)
		}
		add(cfg.ID)
		return nil
	})
	if err != nil {
		t.Fatalf("walk configs/models: %v", err)
	}
	var tokens []string
	for tok := range seen {
		tokens = append(tokens, tok)
	}
	sort.Strings(tokens)
	return tokens
}

func isModelAgnosticTarget(rel string) bool {
	if strings.HasPrefix(rel, ".git/") || strings.HasSuffix(rel, "_test.go") {
		return false
	}
	if strings.HasSuffix(rel, ".sh") {
		return true
	}
	if strings.HasSuffix(rel, ".go") && (strings.HasPrefix(rel, "cmd/") || strings.HasPrefix(rel, "internal/")) {
		return true
	}
	if strings.HasPrefix(rel, "t4x2-kaggle-engine/bench/") {
		switch filepath.Ext(rel) {
		case ".cpp", ".hpp", ".c", ".h", ".cu":
			return true
		}
	}
	return false
}

func TestModelAgnosticCode(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)
	tokens := loadModelTokens(t, root)
	patterns := make([]*regexp.Regexp, 0, len(tokens))
	for _, tok := range tokens {
		patterns = append(patterns, regexp.MustCompile(`(?i)`+regexp.QuoteMeta(tok)))
	}

	scanned := 0
	for _, rel := range trackedFiles(t, root) {
		if !isModelAgnosticTarget(rel) {
			continue
		}
		data, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(rel)))
		if err != nil {
			t.Fatalf("read %s: %v", rel, err)
		}
		scanned++
		lines := strings.Split(string(data), "\n")
		for idx, line := range lines {
			for _, re := range patterns {
				if loc := re.FindString(line); loc != "" {
					t.Errorf("hardcoded model token in %s:%d: matched %q", rel, idx+1, loc)
				}
			}
		}
	}
	if scanned == 0 {
		t.Fatal("expected to scan at least one non-test Go/shell/bench file")
	}
}
