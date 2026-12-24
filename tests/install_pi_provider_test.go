package tests

import (
	"bytes"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

const expectedKaggleProviderJSON = `{"baseUrl":"http://127.0.0.1:18080/v1","apiKey":"kgrun-local","api":"openai-completions","authHeader":false,"models":[{"id":"mellum","name":"Mellum2.1-12B-A2.5B-Thinking","reasoning":true,"input":["text"],"contextWindow":8192,"maxTokens":4096,"cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0}}]}`

func installScriptPath(t *testing.T) string {
	t.Helper()
	return filepath.Join(repoRoot(t), "scripts", "install-pi-provider.sh")
}

func runInstallScript(t *testing.T, script string, args []string, extraEnv ...string) (string, error) {
	t.Helper()
	cmd := exec.Command(script, args...)
	cmd.Env = append(os.Environ(), extraEnv...)
	var out bytes.Buffer
	cmd.Stdout = &out
	cmd.Stderr = &out
	err := cmd.Run()
	return out.String(), err
}

func TestInstallPiProviderStatic(t *testing.T) {
	script := installScriptPath(t)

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
}

func TestInstallPiProviderFreshAndIdempotent(t *testing.T) {
	script := installScriptPath(t)

	var wantKaggle any
	if err := json.Unmarshal([]byte(expectedKaggleProviderJSON), &wantKaggle); err != nil {
		t.Fatalf("unmarshal expected kaggle schema: %v", err)
	}

	t.Run("fresh_missing_parent_dir", func(t *testing.T) {
		agentDir := filepath.Join(t.TempDir(), "nested", "agent")
		modelsFile := filepath.Join(agentDir, "models.json")

		out, err := runInstallScript(t, script, []string{"--models-file", modelsFile})
		if err != nil {
			t.Fatalf("install fresh failed: %v\n%s", err, out)
		}

		raw, err := os.ReadFile(modelsFile)
		if err != nil {
			t.Fatalf("read created models.json: %v", err)
		}
		var doc map[string]any
		if err := json.Unmarshal(raw, &doc); err != nil {
			t.Fatalf("invalid JSON in %s: %v", modelsFile, err)
		}
		providers, ok := doc["providers"].(map[string]any)
		if !ok {
			t.Fatalf("missing providers object in %s", string(raw))
		}
		if !reflect.DeepEqual(providers["kaggle"], wantKaggle) {
			t.Fatalf("providers.kaggle mismatch:\ngot:  %#v\nwant: %#v", providers["kaggle"], wantKaggle)
		}

		// No settings.json created
		if _, err := os.Stat(filepath.Join(agentDir, "settings.json")); !os.IsNotExist(err) {
			t.Fatalf("settings.json must not be created")
		}

		// No backup on fresh create
		baks, _ := filepath.Glob(modelsFile + ".bak.*")
		if len(baks) != 0 {
			t.Fatalf("expected 0 backup files on fresh create, got %v", baks)
		}

		// Verify with pi CLI if available
		if piBin, err := exec.LookPath("pi"); err == nil {
			cmd := exec.Command(piBin, "--agent-dir", agentDir, "--list-models", "kaggle")
			piOut, piErr := cmd.CombinedOutput()
			if piErr != nil {
				t.Fatalf("pi --agent-dir %s --list-models kaggle failed: %v\n%s", agentDir, piErr, string(piOut))
			}
			text := string(piOut)
			if !strings.Contains(text, "kaggle") || !strings.Contains(text, "mellum") {
				t.Fatalf("pi --list-models kaggle output missing kaggle/mellum:\n%s", text)
			}
		}
	})

	t.Run("merge_preserve_backup_and_idempotent", func(t *testing.T) {
		agentDir := t.TempDir()
		modelsFile := filepath.Join(agentDir, "models.json")
		const placeholderKey = "placeholder-keep-secret"

		initial := map[string]any{
			"extraTopLevel": map[string]any{"keep": true},
			"providers": map[string]any{
				"other": map[string]any{
					"baseUrl": "https://other.invalid/v1",
					"apiKey":  placeholderKey,
					"api":     "openai-completions",
					"models":  []any{},
				},
			},
		}
		initialBytes, err := json.MarshalIndent(initial, "", "  ")
		if err != nil {
			t.Fatalf("marshal initial: %v", err)
		}
		if err := os.WriteFile(modelsFile, append(initialBytes, '\n'), 0o600); err != nil {
			t.Fatalf("write initial models.json: %v", err)
		}

		// First run via PI_MODELS_FILE env var
		out1, err := runInstallScript(t, script, nil, "PI_MODELS_FILE="+modelsFile)
		if err != nil {
			t.Fatalf("install merge failed: %v\n%s", err, out1)
		}
		if strings.Contains(out1, placeholderKey) {
			t.Fatalf("script output leaked existing provider apiKey: %s", out1)
		}

		after1, err := os.ReadFile(modelsFile)
		if err != nil {
			t.Fatalf("read merged models.json: %v", err)
		}
		var doc map[string]any
		if err := json.Unmarshal(after1, &doc); err != nil {
			t.Fatalf("invalid merged JSON: %v", err)
		}
		if !reflect.DeepEqual(doc["extraTopLevel"], map[string]any{"keep": true}) {
			t.Fatalf("extraTopLevel was not preserved: %#v", doc["extraTopLevel"])
		}
		providers, ok := doc["providers"].(map[string]any)
		if !ok {
			t.Fatalf("missing providers object after merge")
		}
		other, ok := providers["other"].(map[string]any)
		if !ok || other["apiKey"] != placeholderKey {
			t.Fatalf("existing provider 'other' was not preserved: %#v", providers["other"])
		}
		if !reflect.DeepEqual(providers["kaggle"], wantKaggle) {
			t.Fatalf("providers.kaggle mismatch after merge:\ngot:  %#v\nwant: %#v", providers["kaggle"], wantKaggle)
		}

		baks1, err := filepath.Glob(modelsFile + ".bak.*")
		if err != nil || len(baks1) != 1 {
			t.Fatalf("expected exactly 1 backup file after merge, got %v (err=%v)", baks1, err)
		}

		// Second run must be idempotent: rc=0, byte-for-byte identical, no extra .bak
		out2, err := runInstallScript(t, script, []string{"--models-file", modelsFile})
		if err != nil {
			t.Fatalf("idempotent second run failed: %v\n%s", err, out2)
		}
		if strings.Contains(out2, placeholderKey) {
			t.Fatalf("second run output leaked existing provider apiKey: %s", out2)
		}
		after2, err := os.ReadFile(modelsFile)
		if err != nil {
			t.Fatalf("read models.json after second run: %v", err)
		}
		if !bytes.Equal(after1, after2) {
			t.Fatalf("second run modified models.json:\nbefore:\n%s\nafter:\n%s", string(after1), string(after2))
		}
		baks2, err := filepath.Glob(modelsFile + ".bak.*")
		if err != nil || len(baks2) != 1 {
			t.Fatalf("expected still 1 backup file after idempotent run, got %v (err=%v)", baks2, err)
		}
	})

	t.Run("malformed_json_fails_without_overwrite", func(t *testing.T) {
		agentDir := t.TempDir()
		modelsFile := filepath.Join(agentDir, "models.json")
		badContent := []byte("{ not valid json\n")
		if err := os.WriteFile(modelsFile, badContent, 0o600); err != nil {
			t.Fatalf("write malformed models.json: %v", err)
		}

		_, err := runInstallScript(t, script, []string{"--models-file", modelsFile})
		if err == nil {
			t.Fatalf("expected non-zero exit on malformed JSON")
		}

		after, readErr := os.ReadFile(modelsFile)
		if readErr != nil {
			t.Fatalf("read models.json after failed run: %v", readErr)
		}
		if !bytes.Equal(badContent, after) {
			t.Fatalf("malformed file was overwritten: got %q, want %q", string(after), string(badContent))
		}
		baks, _ := filepath.Glob(modelsFile + ".bak.*")
		if len(baks) != 0 {
			t.Fatalf("expected no backup file on malformed JSON failure, got %v", baks)
		}
	})
}
