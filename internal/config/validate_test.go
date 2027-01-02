package config_test

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/config"
)

func TestLoadRejectsUnexpectedProviderIDAndUnsafeEngineHFURL(t *testing.T) {
	for _, badProv := range []string{"", "openai", "canary-untrusted-cwd", "../kaggle"} {
		dir := makeValidConfigsDir(t)
		writeJSON(t, filepath.Join(dir, "defaults.json"), map[string]any{
			"schema_version":   2,
			"default_hardware": "hw-a",
			"default_engine":   "eng-a",
			"default_model":    nil,
			"default_suite":    "suite-a",
			"proxy_listen":     "127.0.0.1:18080",
			"provider_id":      badProv,
		})
		if _, err := config.Load(dir, config.LoadOptions{}); err == nil || !strings.Contains(err.Error(), "provider_id") {
			t.Fatalf("provider_id=%q: expected provider_id error, got %v", badProv, err)
		}
	}

	mutateEngine := func(t *testing.T, fn func(map[string]any)) error {
		t.Helper()
		dir := makeValidConfigsDir(t)
		p := filepath.Join(dir, "engines", "eng-a.json")
		raw, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		var m map[string]any
		if err := json.Unmarshal(raw, &m); err != nil {
			t.Fatal(err)
		}
		fn(m["artifacts"].(map[string]any))
		writeJSON(t, p, m)
		_, err = config.Load(dir, config.LoadOptions{})
		return err
	}

	badHFURLs := []string{
		"http://huggingface.co/owner/repo/resolve/main/eng.tar.gz",
		"https://evil.example/eng.tar.gz",
		"https://huggingface.co.evil.example/eng.tar.gz",
		"https://user:pass@huggingface.co/owner/repo/resolve/main/eng.tar.gz",
		"https://huggingface.co:8443/owner/repo/resolve/main/eng.tar.gz",
		"https://huggingface.co/",
		"https://huggingface.co/owner/../etc/passwd",
		" https://huggingface.co/owner/repo/resolve/main/eng.tar.gz",
	}
	for _, badURL := range badHFURLs {
		if err := mutateEngine(t, func(art map[string]any) {
			art["hf_url"] = badURL
		}); err == nil {
			t.Fatalf("hf_url=%q: expected error, got nil", badURL)
		}
	}

	// Non-empty hf_url without archive_sha256 or binary_sha256 must fail.
	if err := mutateEngine(t, func(art map[string]any) {
		art["hf_url"] = "https://huggingface.co/owner/repo/resolve/main/eng.tar.gz"
		art["archive_sha256"] = ""
		art["binary_sha256"] = ""
	}); err == nil || !strings.Contains(err.Error(), "sha256") {
		t.Fatalf("expected sha256 error when hf_url set without checksums, got: %v", err)
	}

	// Valid hf.co URL with binary_sha256 only must pass.
	if err := mutateEngine(t, func(art map[string]any) {
		art["hf_url"] = "https://hf.co/owner/repo/resolve/main/eng.tar.gz"
		art["archive_sha256"] = ""
		art["binary_sha256"] = testSHA
	}); err != nil {
		t.Fatalf("valid hf.co with binary_sha256 failed: %v", err)
	}
}
