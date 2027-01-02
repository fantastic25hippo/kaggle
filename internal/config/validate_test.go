package config_test

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/config"
)

func TestValidateModelActiveRejectsZeroSHA256(t *testing.T) {
	t.Parallel()
	zeroSHA := strings.Repeat("0", 64)

	mutateModel := func(t *testing.T, dir, status, sha string) {
		t.Helper()
		path := filepath.Join(dir, "models", "model-a.json")
		raw, err := os.ReadFile(path)
		if err != nil {
			t.Fatalf("read %s: %v", path, err)
		}
		var doc map[string]any
		if err := json.Unmarshal(raw, &doc); err != nil {
			t.Fatalf("unmarshal %s: %v", path, err)
		}
		doc["status"] = status
		artifact := doc["artifact"].(map[string]any)
		files := artifact["files"].([]any)
		files[0].(map[string]any)["sha256"] = sha
		writeJSON(t, path, doc)
	}

	t.Run("active with 64 zeros is rejected", func(t *testing.T) {
		dir := makeValidConfigsDir(t)
		mutateModel(t, dir, "active", zeroSHA)
		_, err := config.Load(dir, config.LoadOptions{})
		if err == nil {
			t.Fatal("expected config.Load to reject active model with 64-zero sha256")
		}
		if !strings.Contains(err.Error(), "placeholder sha256") {
			t.Fatalf("expected placeholder sha256 error, got: %v", err)
		}
	})

	t.Run("active with verified sha256 is accepted", func(t *testing.T) {
		dir := makeValidConfigsDir(t)
		mutateModel(t, dir, "active", testSHA)
		if _, err := config.Load(dir, config.LoadOptions{}); err != nil {
			t.Fatalf("expected active model with real sha256 to load: %v", err)
		}
	})

	for _, status := range []string{"candidate", "experimental", "archived"} {
		t.Run(status+" with 64 zeros is accepted", func(t *testing.T) {
			dir := makeValidConfigsDir(t)
			mutateModel(t, dir, status, zeroSHA)
			bundle, err := config.Load(dir, config.LoadOptions{})
			if err != nil {
				t.Fatalf("expected %s model with 64-zero sha256 to load: %v", status, err)
			}
			if got := bundle.Models["model-a"].Status; got != status {
				t.Fatalf("status = %q, want %q", got, status)
			}
		})
	}
}

func TestLoadRepoConfigsCandidateZeroSHA256Allowed(t *testing.T) {
	t.Parallel()
	bundle, err := config.Load(filepath.Join("..", "..", "configs"), config.LoadOptions{})
	if err != nil {
		t.Fatalf("load repo configs: %v", err)
	}
	cand, ok := bundle.Models["muse-glimmer-1.5-30b-ud-q4xl"]
	if !ok {
		t.Fatal("expected candidate model muse-glimmer-1.5-30b-ud-q4xl in repo configs")
	}
	if cand.Status != "candidate" {
		t.Fatalf("muse-glimmer-1.5-30b-ud-q4xl status = %q, want candidate", cand.Status)
	}
}
