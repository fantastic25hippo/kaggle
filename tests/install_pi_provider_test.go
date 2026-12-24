package tests

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"regexp"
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
	if !strings.Contains(content, "T3_SETTINGS_FILE") || !strings.Contains(content, "PI_CODING_AGENT_DIR") {
		t.Fatalf("script must inspect T3_SETTINGS_FILE for PI_CODING_AGENT_DIR profiles")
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

func runInstallScriptEnv(t *testing.T, script string, env []string) (string, error) {
	t.Helper()
	cmd := exec.Command(script)
	cmd.Env = env
	var out bytes.Buffer
	cmd.Stdout = &out
	cmd.Stderr = &out
	err := cmd.Run()
	return out.String(), err
}

func installEnvWithout(keys ...string) []string {
	drop := map[string]bool{}
	for _, k := range keys {
		drop[k] = true
	}
	var env []string
	for _, kv := range os.Environ() {
		k, _, _ := strings.Cut(kv, "=")
		if !drop[k] {
			env = append(env, kv)
		}
	}
	return env
}

func TestInstallPiProviderAutoRegistersT3Profiles(t *testing.T) {
	script := installScriptPath(t)

	var wantKaggle any
	if err := json.Unmarshal([]byte(expectedKaggleProviderJSON), &wantKaggle); err != nil {
		t.Fatalf("unmarshal expected kaggle schema: %v", err)
	}

	tmp := t.TempDir()
	homeDir := filepath.Join(tmp, "home")
	primaryFile := filepath.Join(homeDir, ".pi", "agent", "models.json")
	profileDir := filepath.Join(tmp, "colab-t3-profile")
	profileModels := filepath.Join(profileDir, "models.json")
	profileSettings := filepath.Join(profileDir, "settings.json")
	extFile := filepath.Join(profileDir, "extensions", "colrun-provider.js")
	t3Settings := filepath.Join(tmp, "t3-settings.json")

	primaryInitial := []byte("{\n  \"providers\": {\n    \"localOther\": {\n      \"baseUrl\": \"http://127.0.0.1:19999/v1\",\n      \"apiKey\": \"placeholder-primary-keep\",\n      \"api\": \"openai-completions\",\n      \"models\": []\n    }\n  }\n}\n")
	profileInitial := map[string]any{
		"extraTopLevel": map[string]any{"keep": true},
		"providers": map[string]any{
			"opendesign": map[string]any{
				"baseUrl":    "https://amr-link.open-design.ai/v1",
				"apiKey":     "placeholder-opendesign-keep",
				"api":        "openai-responses",
				"authHeader": true,
				"models":     []any{map[string]any{"id": "deepseek-v4.1-flash-1214", "name": "opendesign/deepseek-v4.1-flash-1214", "reasoning": true, "input": []any{"text"}, "contextWindow": 1048576, "maxTokens": 65536}},
			},
		},
	}
	profileInitialBytes, err := json.MarshalIndent(profileInitial, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	profileInitialBytes = append(profileInitialBytes, '\n')
	profileSettingsBytes := []byte("{\n  \"compaction\": {\"enabled\": true, \"reserveTokens\": 27648},\n  \"defaultProvider\": \"opendesign\",\n  \"defaultModel\": \"deepseek-v4.1-flash-1214\"\n}\n")
	extBytes := []byte("// colrun-provider.js placeholder\nexport default {};\n")
	t3SettingsBytes := []byte(fmt.Sprintf(`{
  "providerInstances": {
    "pi": {
      "driver": "pi",
      "displayName": "Pi",
      "enabled": true,
      "environment": [
        {"name": "PI_CODING_AGENT_DIR", "value": %q, "sensitive": false}
      ]
    },
    "opencode": {
      "driver": "opencode",
      "environment": [
        {"name": "PI_CODING_AGENT_DIR", "value": %q, "sensitive": false}
      ]
    }
  },
  "keepKey": true
}
`, profileDir, filepath.Join(tmp, "not-a-pi-profile")))

	for path, data := range map[string][]byte{
		primaryFile:     primaryInitial,
		profileModels:   profileInitialBytes,
		profileSettings: profileSettingsBytes,
		extFile:         extBytes,
		t3Settings:      t3SettingsBytes,
	} {
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, data, 0o600); err != nil {
			t.Fatal(err)
		}
	}

	var wantProfileDoc map[string]any
	if err := json.Unmarshal(profileInitialBytes, &wantProfileDoc); err != nil {
		t.Fatal(err)
	}
	wantOpenDesign := wantProfileDoc["providers"].(map[string]any)["opendesign"]
	wantExtra := wantProfileDoc["extraTopLevel"]

	env := installEnvWithout("PI_MODELS_FILE", "PI_CODING_AGENT_DIR", "T3_SETTINGS_FILE", "HOME")
	env = append(env, "HOME="+homeDir, "T3_SETTINGS_FILE="+t3Settings)

	out1, err := runInstallScriptEnv(t, script, env)
	if err != nil {
		t.Fatalf("auto-register failed: %v\n%s", err, out1)
	}
	if strings.Contains(out1, "placeholder-primary-keep") || strings.Contains(out1, "placeholder-opendesign-keep") {
		t.Fatalf("script output leaked provider apiKey: %s", out1)
	}

	primaryAfter, err := os.ReadFile(primaryFile)
	if err != nil {
		t.Fatalf("read primary models.json: %v", err)
	}
	var primaryDoc map[string]any
	if err := json.Unmarshal(primaryAfter, &primaryDoc); err != nil {
		t.Fatalf("invalid primary JSON: %v", err)
	}
	primaryProviders := primaryDoc["providers"].(map[string]any)
	if !reflect.DeepEqual(primaryProviders["kaggle"], wantKaggle) {
		t.Fatalf("primary providers.kaggle mismatch:\ngot:  %#v\nwant: %#v", primaryProviders["kaggle"], wantKaggle)
	}
	if other, ok := primaryProviders["localOther"].(map[string]any); !ok || other["apiKey"] != "placeholder-primary-keep" {
		t.Fatalf("primary existing provider not preserved: %#v", primaryProviders["localOther"])
	}

	profileAfter, err := os.ReadFile(profileModels)
	if err != nil {
		t.Fatalf("read profile models.json: %v", err)
	}
	var profileDoc map[string]any
	if err := json.Unmarshal(profileAfter, &profileDoc); err != nil {
		t.Fatalf("invalid profile JSON: %v", err)
	}
	profileProviders := profileDoc["providers"].(map[string]any)
	if !reflect.DeepEqual(profileProviders["kaggle"], wantKaggle) {
		t.Fatalf("profile providers.kaggle mismatch:\ngot:  %#v\nwant: %#v", profileProviders["kaggle"], wantKaggle)
	}
	if !reflect.DeepEqual(profileProviders["opendesign"], wantOpenDesign) {
		t.Fatalf("opendesign provider was not preserved:\ngot:  %#v\nwant: %#v", profileProviders["opendesign"], wantOpenDesign)
	}
	if !reflect.DeepEqual(profileDoc["extraTopLevel"], wantExtra) {
		t.Fatalf("profile extraTopLevel was not preserved: %#v", profileDoc["extraTopLevel"])
	}

	for label, path := range map[string]string{
		"T3 settings.json":      t3Settings,
		"profile settings.json": profileSettings,
		"colrun-provider.js":    extFile,
	} {
		var want []byte
		switch path {
		case t3Settings:
			want = t3SettingsBytes
		case profileSettings:
			want = profileSettingsBytes
		case extFile:
			want = extBytes
		}
		got, err := os.ReadFile(path)
		if err != nil {
			t.Fatalf("read %s: %v", label, err)
		}
		if !bytes.Equal(got, want) {
			t.Fatalf("%s was modified", label)
		}
	}
	if _, err := os.Stat(filepath.Join(homeDir, ".pi", "agent", "settings.json")); !os.IsNotExist(err) {
		t.Fatalf("primary settings.json must not be created")
	}
	if _, err := os.Stat(filepath.Join(tmp, "not-a-pi-profile", "models.json")); !os.IsNotExist(err) {
		t.Fatalf("non-Pi provider profile must not be modified")
	}

	backupRe := regexp.MustCompile(`\.bak\.\d{8}T\d{6}Z$`)
	primaryBaks, _ := filepath.Glob(primaryFile + ".bak.*")
	profileBaks, _ := filepath.Glob(profileModels + ".bak.*")
	if len(primaryBaks) != 1 || len(profileBaks) != 1 {
		t.Fatalf("expected 1 backup per updated models.json, got primary=%v profile=%v", primaryBaks, profileBaks)
	}
	if !backupRe.MatchString(primaryBaks[0]) || !backupRe.MatchString(profileBaks[0]) {
		t.Fatalf("backup filenames must carry UTC timestamp: primary=%q profile=%q", primaryBaks[0], profileBaks[0])
	}
	if sigBaks, _ := filepath.Glob(t3Settings + ".bak.*"); len(sigBaks) != 0 {
		t.Fatalf("T3 settings.json must never get a backup/write: %v", sigBaks)
	}
	if sigBaks, _ := filepath.Glob(profileSettings + ".bak.*"); len(sigBaks) != 0 {
		t.Fatalf("profile settings.json must never get a backup/write: %v", sigBaks)
	}
	if bak, err := os.ReadFile(primaryBaks[0]); err != nil || !bytes.Equal(bak, primaryInitial) {
		t.Fatalf("primary backup content mismatch (err=%v)", err)
	}
	if bak, err := os.ReadFile(profileBaks[0]); err != nil || !bytes.Equal(bak, profileInitialBytes) {
		t.Fatalf("profile backup content mismatch (err=%v)", err)
	}

	out2, err := runInstallScriptEnv(t, script, env)
	if err != nil {
		t.Fatalf("second run failed: %v\n%s", err, out2)
	}
	if strings.Count(out2, "already up to date") != 2 {
		t.Fatalf("second run should report both targets up to date:\n%s", out2)
	}
	primaryAgain, _ := os.ReadFile(primaryFile)
	profileAgain, _ := os.ReadFile(profileModels)
	if !bytes.Equal(primaryAfter, primaryAgain) || !bytes.Equal(profileAfter, profileAgain) {
		t.Fatalf("second run modified models.json files")
	}
	primaryBaks2, _ := filepath.Glob(primaryFile + ".bak.*")
	profileBaks2, _ := filepath.Glob(profileModels + ".bak.*")
	if len(primaryBaks2) != 1 || len(profileBaks2) != 1 {
		t.Fatalf("second run created extra backups: primary=%v profile=%v", primaryBaks2, profileBaks2)
	}
}
