package config_test

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/config"
)

func mutateEngineJSON(t *testing.T, fn func(map[string]any)) error {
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
	fn(m)
	writeJSON(t, p, m)
	_, err = config.Load(dir, config.LoadOptions{})
	return err
}

func mutateModelJSON(t *testing.T, fn func(map[string]any)) error {
	t.Helper()
	dir := makeValidConfigsDir(t)
	p := filepath.Join(dir, "models", "model-a.json")
	raw, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	var m map[string]any
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatal(err)
	}
	fn(m)
	writeJSON(t, p, m)
	_, err = config.Load(dir, config.LoadOptions{})
	return err
}

func TestValidateEngineRequiredArtifactHashes(t *testing.T) {
	t.Run("hf_url_requires_archive_sha256", func(t *testing.T) {
		err := mutateEngineJSON(t, func(m map[string]any) {
			a := m["artifacts"].(map[string]any)
			a["kaggle_input_path"] = ""
			a["hf_url"] = "https://example.invalid/eng.tar.gz"
			a["archive_sha256"] = ""
		})
		if err == nil {
			t.Fatal("expected error when hf_url is set with empty archive_sha256")
		}
	})

	t.Run("kaggle_input_path_requires_archive_sha256", func(t *testing.T) {
		err := mutateEngineJSON(t, func(m map[string]any) {
			a := m["artifacts"].(map[string]any)
			a["kaggle_input_path"] = "eng-a/eng.tar.gz"
			a["hf_url"] = ""
			a["archive_sha256"] = ""
		})
		if err == nil {
			t.Fatal("expected error when kaggle_input_path is set with empty archive_sha256")
		}
	})

	t.Run("kaggle_binary_path_requires_binary_sha256", func(t *testing.T) {
		err := mutateEngineJSON(t, func(m map[string]any) {
			a := m["artifacts"].(map[string]any)
			a["kaggle_binary_path"] = "bin/server"
			a["binary_sha256"] = ""
		})
		if err == nil {
			t.Fatal("expected error when kaggle_binary_path is set with empty binary_sha256")
		}
	})

	t.Run("empty_sources_allow_empty_hashes", func(t *testing.T) {
		err := mutateEngineJSON(t, func(m map[string]any) {
			a := m["artifacts"].(map[string]any)
			a["kaggle_input_path"] = ""
			a["kaggle_binary_path"] = ""
			a["hf_url"] = ""
			a["archive_sha256"] = ""
			a["binary_sha256"] = ""
		})
		if err != nil {
			t.Fatalf("expected empty sources with empty hashes to pass, got %v", err)
		}
	})
}

func TestValidateArtifactHTTPSURLs(t *testing.T) {
	badURLs := []string{
		"file:///tmp/canary-engine.tar.gz",
		"http://example.invalid/eng.tar.gz",
		"ftp://example.invalid/eng.tar.gz",
		"https:///no-host/eng.tar.gz",
		"https://",
		"https://example.invalid/eng\n.tar.gz",
	}
	for _, u := range badURLs {
		t.Run("engine_"+u, func(t *testing.T) {
			err := mutateEngineJSON(t, func(m map[string]any) {
				m["artifacts"].(map[string]any)["hf_url"] = u
			})
			if err == nil {
				t.Fatalf("expected error for engine hf_url %q", u)
			}
		})
		t.Run("model_"+u, func(t *testing.T) {
			err := mutateModelJSON(t, func(m map[string]any) {
				m["artifact"].(map[string]any)["url"] = u
			})
			if err == nil {
				t.Fatalf("expected error for model url %q", u)
			}
		})
	}
}

func TestValidateKaggleInputPaths(t *testing.T) {
	badPaths := []string{
		"/kaggle/input/eng-a/eng.tar.gz",
		"/etc/passwd",
		"../../tmp/canary-engine",
		"datasets/foo/../../etc/passwd",
		"datasets/foo/..",
		"..",
		`datasets\foo\bar`,
		"datasets/foo\nbar",
		"datasets/foo\rbar",
		"datasets/foo\x00bar",
		"datasets/foo\tbar",
	}
	for _, p := range badPaths {
		t.Run("engine_bin_"+p, func(t *testing.T) {
			err := mutateEngineJSON(t, func(m map[string]any) {
				m["artifacts"].(map[string]any)["kaggle_binary_path"] = p
			})
			if err == nil {
				t.Fatalf("expected error for kaggle_binary_path %q", p)
			}
		})
		t.Run("engine_arc_"+p, func(t *testing.T) {
			err := mutateEngineJSON(t, func(m map[string]any) {
				m["artifacts"].(map[string]any)["kaggle_input_path"] = p
			})
			if err == nil {
				t.Fatalf("expected error for engine kaggle_input_path %q", p)
			}
		})
		t.Run("model_input_"+p, func(t *testing.T) {
			err := mutateModelJSON(t, func(m map[string]any) {
				m["artifact"].(map[string]any)["kaggle_input_path"] = p
			})
			if err == nil {
				t.Fatalf("expected error for model kaggle_input_path %q", p)
			}
		})
	}

	// Non-traversal double dots inside a filename segment remain valid.
	if err := mutateModelJSON(t, func(m map[string]any) {
		m["artifact"].(map[string]any)["kaggle_input_path"] = "datasets/owner/model..v2/file.gguf"
	}); err != nil {
		t.Fatalf("expected non-traversal '..' in filename to pass, got %v", err)
	}
}

func TestValidateRejectsNewlineAndControlCharsInArgsAndEnv(t *testing.T) {
	badVals := []string{
		"--canary-flag\n--injected-arg",
		"--canary-flag\r--injected-arg",
		"--canary-flag\x00--injected-arg",
	}
	for _, bad := range badVals {
		t.Run("default_args", func(t *testing.T) {
			err := mutateEngineJSON(t, func(m map[string]any) {
				m["runtime"].(map[string]any)["default_args"] = []string{"--host", "127.0.0.1", bad}
			})
			if err == nil {
				t.Fatalf("expected error for default_args %q", bad)
			}
		})
		t.Run("p2p_extra_args", func(t *testing.T) {
			err := mutateEngineJSON(t, func(m map[string]any) {
				m["p2p_overrides"].(map[string]any)["true"] = map[string]any{"extra_args": []string{bad}}
			})
			if err == nil {
				t.Fatalf("expected error for p2p extra_args %q", bad)
			}
		})
		t.Run("flag_map_value", func(t *testing.T) {
			err := mutateEngineJSON(t, func(m map[string]any) {
				m["runtime"].(map[string]any)["flag_map"].(map[string]any)["alias"] = []string{bad}
			})
			if err == nil {
				t.Fatalf("expected error for flag_map value %q", bad)
			}
		})
		t.Run("default_env", func(t *testing.T) {
			err := mutateEngineJSON(t, func(m map[string]any) {
				m["runtime"].(map[string]any)["default_env"] = map[string]string{"CUDA_VISIBLE_DEVICES": bad}
			})
			if err == nil {
				t.Fatalf("expected error for default_env %q", bad)
			}
		})
		t.Run("model_override_extra_args", func(t *testing.T) {
			err := mutateModelJSON(t, func(m map[string]any) {
				m["engine_overrides"].(map[string]any)["llamacpp"].(map[string]any)["extra_args"] = []string{bad}
			})
			if err == nil {
				t.Fatalf("expected error for model extra_args %q", bad)
			}
		})
		t.Run("model_override_env", func(t *testing.T) {
			err := mutateModelJSON(t, func(m map[string]any) {
				m["engine_overrides"].(map[string]any)["llamacpp"].(map[string]any)["env"] = map[string]string{"NCCL_P2P_LEVEL": bad}
			})
			if err == nil {
				t.Fatalf("expected error for model env %q", bad)
			}
		})
	}
}
