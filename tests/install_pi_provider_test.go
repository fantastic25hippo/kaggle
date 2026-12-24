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

const expectedKaggleProviderJSON = `{"baseUrl":"http://127.0.0.1:18080/v1","apiKey":"kgrun-local","api":"openai-completions","authHeader":false,"models":[{"id":"mellum","name":"Mellum2.1-12B-A2.5B-Thinking","reasoning":true,"input":["text"],"contextWindow":65536,"maxTokens":16384,"cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0}}]}`

const canonicalManifestJSON = `{
  "schema_version": 1,
  "default_model": "mellum",
  "engine": {
    "url": "https://huggingface.co/avgrocketman/colab-compile-cache/resolve/165e20b760de22163de47254fe7f63515e57f23e/cpp/llamacpp/7de1119f/t4-sm_75-cu130/llama-server-t4-sm_75-cu130-7de1119f.tar.gz",
    "sha256": "83d7c9d3e5573cdd4f9f95fb008a881c49b95aa0fa4741fc21f40d68a8850867",
    "kaggle_input_path": "kgrun-engine-t4/llama-server-t4-sm_75-cu130-7de1119f.tar.gz"
  },
  "models": [
    {
      "id": "mellum",
      "name": "Mellum2.1-12B-A2.5B-Thinking",
      "gguf_url": "https://huggingface.co/avgrocketman/Mellum2.1-12B-A2.5B-Thinking-GGUF/resolve/c5575f4ff6969b858a1c1c80b78a32c987aa99d9/Mellum2.1-12B-A2.5B-Thinking-Q4_K_M.gguf",
      "gguf_sha256": "ecc4d5b8107fc219e23c494b2d107552137637b6c6002ee713e0ba8af7fa2755",
      "kaggle_input_path": "mellum2-1-12b-a2-5b-thinking-gguf/Mellum2.1-12B-A2.5B-Thinking-Q4_K_M.gguf",
      "cuda_visible_devices": "0",
      "split_mode": "none",
      "n_ctx": 65536,
      "max_tokens": 16384,
      "kv_type": "f16",
      "reasoning": true,
      "input": ["text"],
      "extra_args": ["--jinja"]
    }
  ]
}
`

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

func runInstallScriptArgsEnv(t *testing.T, script string, args []string, env []string) (string, error) {
	t.Helper()
	cmd := exec.Command(script, args...)
	cmd.Env = env
	var out bytes.Buffer
	cmd.Stdout = &out
	cmd.Stderr = &out
	err := cmd.Run()
	return out.String(), err
}

func writeManifestFixture(t *testing.T, content string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "models.json")
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatalf("write manifest fixture: %v", err)
	}
	return path
}

func writeCanonicalManifest(t *testing.T) string {
	t.Helper()
	return writeManifestFixture(t, canonicalManifestJSON)
}

func writeMultiModelManifest(t *testing.T) string {
	t.Helper()
	var doc map[string]any
	if err := json.Unmarshal([]byte(canonicalManifestJSON), &doc); err != nil {
		t.Fatalf("unmarshal canonical manifest: %v", err)
	}
	models := doc["models"].([]any)
	second := map[string]any{
		"id":                   "second-model",
		"name":                 "Second Model Q4_K_M",
		"gguf_url":             "https://huggingface.co/example/second-model/resolve/0000000000000000000000000000000000000000/second.gguf",
		"gguf_sha256":          "1111111111111111111111111111111111111111111111111111111111111111",
		"kaggle_input_path":    "second-model/second.gguf",
		"cuda_visible_devices": "0,1",
		"split_mode":           "layer",
		"n_ctx":                32768,
		"max_tokens":           8192,
		"kv_type":              "f16",
		"reasoning":            false,
		"input":                []any{"text"},
		"extra_args":           []any{"--jinja"},
	}
	doc["models"] = append(models, second)
	b, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		t.Fatalf("marshal multi-model manifest: %v", err)
	}
	return writeManifestFixture(t, string(b)+"\n")
}

func buildExpectedProvider(t *testing.T, models ...map[string]any) any {
	t.Helper()
	target := map[string]any{
		"baseUrl":    "http://127.0.0.1:18080/v1",
		"apiKey":     "kgrun-local",
		"api":        "openai-completions",
		"authHeader": false,
		"models":     models,
	}
	b, err := json.Marshal(target)
	if err != nil {
		t.Fatalf("marshal expected provider: %v", err)
	}
	var out any
	if err := json.Unmarshal(b, &out); err != nil {
		t.Fatalf("unmarshal expected provider: %v", err)
	}
	return out
}

func expectedModel(id, name string, reasoning bool, input []any, contextWindow, maxTokens int) map[string]any {
	return map[string]any{
		"id":            id,
		"name":          name,
		"reasoning":     reasoning,
		"input":         input,
		"contextWindow": contextWindow,
		"maxTokens":     maxTokens,
		"cost": map[string]any{
			"input":      0,
			"output":     0,
			"cacheRead":  0,
			"cacheWrite": 0,
		},
	}
}

func readKaggleProvider(t *testing.T, modelsFile string) (any, map[string]any) {
	t.Helper()
	raw, err := os.ReadFile(modelsFile)
	if err != nil {
		t.Fatalf("read %s: %v", modelsFile, err)
	}
	var doc map[string]any
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("invalid JSON in %s: %v", modelsFile, err)
	}
	providers, ok := doc["providers"].(map[string]any)
	if !ok {
		t.Fatalf("missing providers object in %s: %s", modelsFile, string(raw))
	}
	return providers["kaggle"], doc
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
	for _, flag := range []string{"--manifest", "--model", "--ctx", "--max-tokens", "--kv-type"} {
		if !strings.Contains(content, flag) {
			t.Fatalf("script must support %s flag", flag)
		}
	}
	if !strings.Contains(content, "KGRUN_MANIFEST_FILE") {
		t.Fatalf("script must support KGRUN_MANIFEST_FILE override")
	}
	if strings.Contains(strings.ToLower(content), "tensor") {
		t.Fatalf("script must never contain a forbidden split mode literal")
	}
}

func TestInstallPiProviderFreshAndIdempotent(t *testing.T) {
	script := installScriptPath(t)
	manifest := writeCanonicalManifest(t)

	var wantKaggle any
	if err := json.Unmarshal([]byte(expectedKaggleProviderJSON), &wantKaggle); err != nil {
		t.Fatalf("unmarshal expected kaggle schema: %v", err)
	}

	t.Run("fresh_missing_parent_dir", func(t *testing.T) {
		agentDir := filepath.Join(t.TempDir(), "nested", "agent")
		modelsFile := filepath.Join(agentDir, "models.json")

		out, err := runInstallScript(t, script, []string{"--models-file", modelsFile, "--manifest", manifest})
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

		// First run via PI_MODELS_FILE + KGRUN_MANIFEST_FILE env vars
		out1, err := runInstallScript(t, script, nil, "PI_MODELS_FILE="+modelsFile, "KGRUN_MANIFEST_FILE="+manifest)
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
		out2, err := runInstallScript(t, script, []string{"--models-file", modelsFile, "--manifest=" + manifest})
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

		_, err := runInstallScript(t, script, []string{"--models-file", modelsFile, "--manifest", manifest})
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
	manifest := writeCanonicalManifest(t)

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

	env := installEnvWithout("PI_MODELS_FILE", "PI_CODING_AGENT_DIR", "T3_SETTINGS_FILE", "KGRUN_MANIFEST_FILE", "HOME")
	env = append(env, "HOME="+homeDir, "T3_SETTINGS_FILE="+t3Settings, "KGRUN_MANIFEST_FILE="+manifest)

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

func TestInstallPiProviderMultiModelAndOverrides(t *testing.T) {
	script := installScriptPath(t)
	manifest := writeMultiModelManifest(t)

	tmp := t.TempDir()
	homeDir := filepath.Join(tmp, "home")
	primaryFile := filepath.Join(homeDir, ".pi", "agent", "models.json")
	profileDir := filepath.Join(tmp, "t3-pi-profile")
	profileModels := filepath.Join(profileDir, "models.json")
	t3Settings := filepath.Join(tmp, "t3-settings.json")

	initial := []byte("{\n  \"providers\": {\n    \"opendesign\": {\n      \"baseUrl\": \"https://amr-link.open-design.ai/v1\",\n      \"apiKey\": \"placeholder-keep\",\n      \"api\": \"openai-responses\",\n      \"models\": []\n    }\n  }\n}\n")
	t3SettingsBytes := []byte(fmt.Sprintf(`{
  "providerInstances": {
    "pi": {
      "driver": "pi",
      "environment": [
        {"name": "PI_CODING_AGENT_DIR", "value": %q, "sensitive": false}
      ]
    }
  }
}
`, profileDir))

	for path, data := range map[string][]byte{
		primaryFile:   initial,
		profileModels: initial,
		t3Settings:    t3SettingsBytes,
	} {
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, data, 0o600); err != nil {
			t.Fatal(err)
		}
	}

	baseEnv := installEnvWithout("PI_MODELS_FILE", "PI_CODING_AGENT_DIR", "T3_SETTINGS_FILE", "KGRUN_MANIFEST_FILE", "HOME")
	baseEnv = append(baseEnv, "HOME="+homeDir, "T3_SETTINGS_FILE="+t3Settings)

	mellumDefault := expectedModel("mellum", "Mellum2.1-12B-A2.5B-Thinking", true, []any{"text"}, 65536, 16384)
	secondDefault := expectedModel("second-model", "Second Model Q4_K_M", false, []any{"text"}, 32768, 8192)

	// Step 1: multi-model manifest registers both models in order in BOTH files.
	out1, err := runInstallScriptArgsEnv(t, script, []string{"--manifest", manifest}, baseEnv)
	if err != nil {
		t.Fatalf("multi-model install failed: %v\n%s", err, out1)
	}
	step1Bytes := map[string][]byte{}
	for label, file := range map[string]string{"primary": primaryFile, "t3-profile": profileModels} {
		got, _ := readKaggleProvider(t, file)
		want := buildExpectedProvider(t, mellumDefault, secondDefault)
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("%s providers.kaggle mismatch after multi-model install:\ngot:  %#v\nwant: %#v", label, got, want)
		}
		baks, _ := filepath.Glob(file + ".bak.*")
		if len(baks) != 1 {
			t.Fatalf("%s expected 1 backup after first install, got %v", label, baks)
		}
		b, err := os.ReadFile(file)
		if err != nil {
			t.Fatalf("%s read after step1: %v", label, err)
		}
		step1Bytes[label] = b
	}

	// Step 2: --model mellum --ctx 131072 updates only mellum across both files with backups.
	out2, err := runInstallScriptArgsEnv(t, script, []string{"--manifest", manifest, "--model", "mellum", "--ctx", "131072"}, baseEnv)
	if err != nil {
		t.Fatalf("ctx override failed: %v\n%s", err, out2)
	}
	mellum128k := expectedModel("mellum", "Mellum2.1-12B-A2.5B-Thinking", true, []any{"text"}, 131072, 16384)
	backupRe := regexp.MustCompile(`\.bak\.\d{8}T\d{6}Z$`)
	for label, file := range map[string]string{"primary": primaryFile, "t3-profile": profileModels} {
		got, _ := readKaggleProvider(t, file)
		want := buildExpectedProvider(t, mellum128k, secondDefault)
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("%s providers.kaggle mismatch after --model/--ctx:\ngot:  %#v\nwant: %#v", label, got, want)
		}
		baks, _ := filepath.Glob(file + ".bak.*")
		if len(baks) == 0 {
			t.Fatalf("%s expected backup after override update, got %v", label, baks)
		}
		foundPrev := false
		for _, bak := range baks {
			if !backupRe.MatchString(bak) {
				t.Fatalf("%s backup filename missing UTC timestamp: %q", label, bak)
			}
			content, readErr := os.ReadFile(bak)
			if readErr == nil && bytes.Equal(content, step1Bytes[label]) {
				foundPrev = true
			}
		}
		if !foundPrev {
			t.Fatalf("%s expected a backup containing pre-override content, backups=%v", label, baks)
		}
	}

	// Step 3: --ctx 8192 without --model targets default_model and clamps maxTokens; --kv-type f16 accepted.
	out3, err := runInstallScriptArgsEnv(t, script, []string{"--manifest=" + manifest, "--ctx=8192", "--kv-type", "f16"}, baseEnv)
	if err != nil {
		t.Fatalf("default model ctx clamp failed: %v\n%s", err, out3)
	}
	mellumClamped := expectedModel("mellum", "Mellum2.1-12B-A2.5B-Thinking", true, []any{"text"}, 8192, 8192)
	for label, file := range map[string]string{"primary": primaryFile, "t3-profile": profileModels} {
		got, _ := readKaggleProvider(t, file)
		want := buildExpectedProvider(t, mellumClamped, secondDefault)
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("%s providers.kaggle mismatch after default --ctx clamp:\ngot:  %#v\nwant: %#v", label, got, want)
		}
	}

	// Step 4: explicit --max-tokens within effective ctx is accepted.
	out4, err := runInstallScriptArgsEnv(t, script, []string{"--manifest", manifest, "--model", "second-model", "--ctx", "65536", "--max-tokens", "12288"}, baseEnv)
	if err != nil {
		t.Fatalf("explicit max-tokens failed: %v\n%s", err, out4)
	}
	secondExplicit := expectedModel("second-model", "Second Model Q4_K_M", false, []any{"text"}, 65536, 12288)
	for label, file := range map[string]string{"primary": primaryFile, "t3-profile": profileModels} {
		got, _ := readKaggleProvider(t, file)
		// Overrides only apply to the targeted model; other models follow the manifest defaults.
		want := buildExpectedProvider(t, mellumDefault, secondExplicit)
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("%s providers.kaggle mismatch after explicit max-tokens:\ngot:  %#v\nwant: %#v", label, got, want)
		}
	}

	// Step 5: rejections must not modify existing target files or create backups.
	rejectFile := filepath.Join(t.TempDir(), "models.json")
	rejectInitial := []byte("{\n  \"providers\": {\n    \"keep\": {\"baseUrl\": \"https://keep.invalid/v1\", \"apiKey\": \"placeholder-reject-keep\", \"api\": \"openai-completions\", \"models\": []}\n  }\n}\n")
	if err := os.WriteFile(rejectFile, rejectInitial, 0o640); err != nil {
		t.Fatal(err)
	}
	rejectCases := []struct {
		name        string
		args        []string
		wantInError string
	}{
		{
			name:        "kv_type_q8_0_rejected",
			args:        []string{"--models-file", rejectFile, "--manifest", manifest, "--kv-type", "q8_0"},
			wantInError: "f16",
		},
		{
			name: "unknown_model_rejected",
			args: []string{"--models-file", rejectFile, "--manifest", manifest, "--model", "does-not-exist", "--ctx", "8192"},
		},
		{
			name: "ctx_too_small_rejected",
			args: []string{"--models-file", rejectFile, "--manifest", manifest, "--ctx", "100"},
		},
		{
			name: "ctx_non_numeric_rejected",
			args: []string{"--models-file", rejectFile, "--manifest", manifest, "--ctx", "abc"},
		},
		{
			name: "max_tokens_zero_rejected",
			args: []string{"--models-file", rejectFile, "--manifest", manifest, "--max-tokens", "0"},
		},
		{
			name: "max_tokens_exceeds_ctx_rejected",
			args: []string{"--models-file", rejectFile, "--manifest", manifest, "--ctx", "8192", "--max-tokens", "9000"},
		},
	}
	for _, tc := range rejectCases {
		t.Run(tc.name, func(t *testing.T) {
			out, err := runInstallScript(t, script, tc.args)
			if err == nil {
				t.Fatalf("expected non-zero exit for args %v:\n%s", tc.args, out)
			}
			if tc.wantInError != "" && !strings.Contains(out, tc.wantInError) {
				t.Fatalf("error output missing %q:\n%s", tc.wantInError, out)
			}
			got, err := os.ReadFile(rejectFile)
			if err != nil {
				t.Fatalf("read reject target: %v", err)
			}
			if !bytes.Equal(got, rejectInitial) {
				t.Fatalf("rejected invocation modified target file:\ngot:\n%s\nwant:\n%s", string(got), string(rejectInitial))
			}
			baks, _ := filepath.Glob(rejectFile + ".bak.*")
			if len(baks) != 0 {
				t.Fatalf("rejected invocation created backups: %v", baks)
			}
		})
	}
}

func TestInstallPiProviderRejectsInvalidFlagsAndManifest(t *testing.T) {
	script := installScriptPath(t)

	validManifest := writeCanonicalManifest(t)

	t.Run("invalid_manifest_cases", func(t *testing.T) {
		targetDir := t.TempDir()
		target := filepath.Join(targetDir, "models.json")
		initial := []byte("{\"providers\":{\"keep\":{\"baseUrl\":\"https://keep.invalid/v1\",\"apiKey\":\"placeholder-keep\",\"api\":\"openai-completions\",\"models\":[]}}}\n")
		if err := os.WriteFile(target, initial, 0o600); err != nil {
			t.Fatal(err)
		}

		mutate := func(t *testing.T, fn func(doc map[string]any)) string {
			t.Helper()
			var doc map[string]any
			if err := json.Unmarshal([]byte(canonicalManifestJSON), &doc); err != nil {
				t.Fatalf("unmarshal canonical manifest: %v", err)
			}
			fn(doc)
			b, err := json.Marshal(doc)
			if err != nil {
				t.Fatalf("marshal mutated manifest: %v", err)
			}
			return string(b) + "\n"
		}

		cases := []struct {
			name     string
			manifest string
			wantMsg  string
		}{
			{
				name:     "malformed_json",
				manifest: "{ not valid json\n",
			},
			{
				name:     "missing_models_array",
				manifest: `{"schema_version":1,"default_model":"mellum"}`,
			},
			{
				name:     "empty_models_array",
				manifest: `{"schema_version":1,"default_model":"mellum","models":[]}`,
			},
			{
				name: "model_kv_type_q8_0",
				manifest: mutate(t, func(doc map[string]any) {
					doc["models"].([]any)[0].(map[string]any)["kv_type"] = "q8_0"
				}),
				wantMsg: "f16",
			},
			{
				name: "invalid_split_mode",
				manifest: mutate(t, func(doc map[string]any) {
					doc["models"].([]any)[0].(map[string]any)["split_mode"] = "invalid-mode"
				}),
			},
			{
				name: "duplicate_model_id",
				manifest: mutate(t, func(doc map[string]any) {
					models := doc["models"].([]any)
					dup := map[string]any{}
					for k, v := range models[0].(map[string]any) {
						dup[k] = v
					}
					doc["models"] = append(models, dup)
				}),
			},
			{
				name: "invalid_model_id",
				manifest: mutate(t, func(doc map[string]any) {
					doc["models"].([]any)[0].(map[string]any)["id"] = "bad id!"
				}),
			},
			{
				name: "empty_model_name",
				manifest: mutate(t, func(doc map[string]any) {
					doc["models"].([]any)[0].(map[string]any)["name"] = "   "
				}),
			},
			{
				name: "n_ctx_too_small",
				manifest: mutate(t, func(doc map[string]any) {
					doc["models"].([]any)[0].(map[string]any)["n_ctx"] = 256
				}),
			},
			{
				name: "max_tokens_exceeds_n_ctx",
				manifest: mutate(t, func(doc map[string]any) {
					doc["models"].([]any)[0].(map[string]any)["max_tokens"] = 70000
				}),
			},
			{
				name: "reasoning_not_boolean",
				manifest: mutate(t, func(doc map[string]any) {
					doc["models"].([]any)[0].(map[string]any)["reasoning"] = "yes"
				}),
			},
			{
				name: "input_non_string_item",
				manifest: mutate(t, func(doc map[string]any) {
					doc["models"].([]any)[0].(map[string]any)["input"] = []any{"text", 7}
				}),
			},
			{
				name: "unknown_default_model",
				manifest: mutate(t, func(doc map[string]any) {
					doc["default_model"] = "missing"
				}),
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				mf := writeManifestFixture(t, tc.manifest)
				out, err := runInstallScript(t, script, []string{"--models-file", target, "--manifest", mf})
				if err == nil {
					t.Fatalf("expected non-zero exit for invalid manifest %s:\n%s", tc.name, out)
				}
				if tc.wantMsg != "" && !strings.Contains(out, tc.wantMsg) {
					t.Fatalf("error output for %s missing %q:\n%s", tc.name, tc.wantMsg, out)
				}
				got, readErr := os.ReadFile(target)
				if readErr != nil {
					t.Fatalf("read target: %v", readErr)
				}
				if !bytes.Equal(got, initial) {
					t.Fatalf("invalid manifest %s modified target file", tc.name)
				}
				baks, _ := filepath.Glob(target + ".bak.*")
				if len(baks) != 0 {
					t.Fatalf("invalid manifest %s created backups: %v", tc.name, baks)
				}
			})
		}
	})

	t.Run("invalid_flag_cases", func(t *testing.T) {
		target := filepath.Join(t.TempDir(), "models.json")
		initial := []byte("{\"providers\":{\"keep\":{\"baseUrl\":\"https://keep.invalid/v1\",\"apiKey\":\"placeholder-keep\",\"api\":\"openai-completions\",\"models\":[]}}}\n")
		if err := os.WriteFile(target, initial, 0o600); err != nil {
			t.Fatal(err)
		}

		missingManifest := filepath.Join(t.TempDir(), "does-not-exist.json")
		cases := []struct {
			name string
			args []string
		}{
			{"unknown_flag", []string{"--models-file", target, "--manifest", validManifest, "--bogus"}},
			{"missing_manifest_value", []string{"--models-file", target, "--manifest"}},
			{"missing_manifest_file", []string{"--models-file", target, "--manifest", missingManifest}},
			{"missing_model_value", []string{"--models-file", target, "--manifest", validManifest, "--model"}},
			{"missing_ctx_value", []string{"--models-file", target, "--manifest", validManifest, "--ctx"}},
			{"missing_max_tokens_value", []string{"--models-file", target, "--manifest", validManifest, "--max-tokens"}},
			{"missing_kv_type_value", []string{"--models-file", target, "--manifest", validManifest, "--kv-type"}},
			{"empty_models_file_value", []string{"--models-file=", "--manifest", validManifest}},
			{"empty_manifest_value", []string{"--models-file", target, "--manifest="}},
			{"invalid_ctx_non_integer", []string{"--models-file", target, "--manifest", validManifest, "--ctx", "1.5"}},
			{"invalid_ctx_below_min", []string{"--models-file", target, "--manifest", validManifest, "--ctx", "511"}},
			{"invalid_max_tokens_below_min", []string{"--models-file", target, "--manifest", validManifest, "--max-tokens", "0"}},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				out, err := runInstallScript(t, script, tc.args)
				if err == nil {
					t.Fatalf("expected non-zero exit for %s:\n%s", tc.name, out)
				}
				got, readErr := os.ReadFile(target)
				if readErr != nil {
					t.Fatalf("read target: %v", readErr)
				}
				if !bytes.Equal(got, initial) {
					t.Fatalf("%s modified target file", tc.name)
				}
				baks, _ := filepath.Glob(target + ".bak.*")
				if len(baks) != 0 {
					t.Fatalf("%s created backups: %v", tc.name, baks)
				}
			})
		}
	})

	t.Run("help_lists_new_flags", func(t *testing.T) {
		out, err := runInstallScript(t, script, []string{"--help"})
		if err != nil {
			t.Fatalf("--help failed: %v\n%s", err, out)
		}
		lower := strings.ToLower(out)
		for _, want := range []string{"usage", "--manifest", "--model", "--ctx", "--max-tokens", "--kv-type"} {
			if !strings.Contains(lower, strings.ToLower(want)) {
				t.Fatalf("--help output missing %q:\n%s", want, out)
			}
		}
	})
}

func TestInstallPiProviderDefaultRepoManifest(t *testing.T) {
	script := installScriptPath(t)
	repoManifest := filepath.Join(repoRoot(t), "kaggle", "models.json")
	if _, err := os.Stat(repoManifest); err != nil {
		t.Fatalf("missing kaggle/models.json: %v", err)
	}

	tmp := t.TempDir()
	homeDir := filepath.Join(tmp, "home")
	modelsFile := filepath.Join(tmp, "models.json")

	env := installEnvWithout("PI_MODELS_FILE", "PI_CODING_AGENT_DIR", "KGRUN_MANIFEST_FILE", "T3_SETTINGS_FILE", "HOME")
	env = append(env, "HOME="+homeDir)
	out, err := runInstallScriptArgsEnv(t, script, []string{"--models-file", modelsFile}, env)
	if err != nil {
		t.Fatalf("default repo manifest install failed: %v\n%s", err, out)
	}

	provider, doc := readKaggleProvider(t, modelsFile)
	mellum := expectedModel("mellum", "Mellum2.1-12B-A2.5B-Thinking", true, []any{"text"}, 65536, 16384)
	qwen := expectedModel("qwen3.6-35b-a3b", "Qwen3.6-35B-A3B-UD-Q4_K_M", true, []any{"text"}, 131072, 16384)
	wantProvider := buildExpectedProvider(t, mellum, qwen)
	if !reflect.DeepEqual(provider, wantProvider) {
		t.Fatalf("default repo manifest providers.kaggle mismatch:\ngot:  %#v\nwant: %#v", provider, wantProvider)
	}
	if _, hasDefaultModel := doc["defaultModel"]; hasDefaultModel {
		t.Fatalf("default repo manifest install must not add Pi defaultModel: %#v", doc)
	}
	if _, hasDefaultProvider := doc["defaultProvider"]; hasDefaultProvider {
		t.Fatalf("default repo manifest install must not add Pi defaultProvider: %#v", doc)
	}

	manifestRaw, err := os.ReadFile(repoManifest)
	if err != nil {
		t.Fatalf("read repo manifest: %v", err)
	}
	var manifestDoc map[string]any
	if err := json.Unmarshal(manifestRaw, &manifestDoc); err != nil {
		t.Fatalf("parse repo manifest: %v", err)
	}
	if manifestDoc["default_model"] != "mellum" {
		t.Fatalf("repo manifest default_model = %#v, want mellum", manifestDoc["default_model"])
	}
}
