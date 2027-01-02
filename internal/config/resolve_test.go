package config

import (
	"os"
	"path/filepath"
	"testing"
)

func writeFakeDefaults(t *testing.T, configsDir string) {
	t.Helper()
	if err := os.MkdirAll(configsDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(configsDir, "defaults.json"), []byte(`{"schema_version":2}`), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestResolveConfigsDirPrecedence(t *testing.T) {
	tmp := t.TempDir()
	cwdRepo := filepath.Join(tmp, "cwd-repo")
	cwdConfigs := filepath.Join(cwdRepo, "configs")
	writeFakeDefaults(t, cwdConfigs)
	cwdNested := filepath.Join(cwdRepo, "a", "b")
	if err := os.MkdirAll(cwdNested, 0o755); err != nil {
		t.Fatal(err)
	}

	exeRepo := filepath.Join(tmp, "exe-repo")
	exeConfigs := filepath.Join(exeRepo, "configs")
	writeFakeDefaults(t, exeConfigs)
	exePath := filepath.Join(exeRepo, "bin", "kgrun")
	if err := os.MkdirAll(filepath.Dir(exePath), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(exePath, []byte("bin"), 0o755); err != nil {
		t.Fatal(err)
	}

	symlinkBinDir := filepath.Join(tmp, "local-bin")
	if err := os.MkdirAll(symlinkBinDir, 0o755); err != nil {
		t.Fatal(err)
	}
	symlinkExe := filepath.Join(symlinkBinDir, "kgrun")
	if err := os.Symlink(exePath, symlinkExe); err != nil {
		t.Fatal(err)
	}

	installedConfigs := filepath.Join(tmp, "installed", "configs")
	writeFakeDefaults(t, installedConfigs)

	outside := filepath.Join(tmp, "outside")
	if err := os.MkdirAll(outside, 0o755); err != nil {
		t.Fatal(err)
	}

	// 1. Explicit flag wins over env, cwd, exe, installed.
	if got := resolveConfigsDirWith("/explicit/cfg", "/env/cfg", cwdNested, exePath, installedConfigs); got != "/explicit/cfg" {
		t.Fatalf("explicit: got %q", got)
	}

	// 2. KGRUN_CONFIGS_DIR wins over cwd, exe, installed.
	if got := resolveConfigsDirWith("", "/env/cfg", cwdNested, exePath, installedConfigs); got != "/env/cfg" {
		t.Fatalf("env: got %q", got)
	}

	// 3. Upward search from cwd wins over exe and installed.
	if got := resolveConfigsDirWith("", "", cwdNested, exePath, installedConfigs); got != cwdConfigs {
		t.Fatalf("cwd upward: got %q want %q", got, cwdConfigs)
	}

	// 4a. Upward search from executable path wins over installed metadata.
	if got := resolveConfigsDirWith("", "", outside, exePath, installedConfigs); got != exeConfigs {
		t.Fatalf("exe upward: got %q want %q", got, exeConfigs)
	}

	// 4b. Symlinked executable resolves to real repo upward.
	if got := resolveConfigsDirWith("", "", outside, symlinkExe, installedConfigs); got != exeConfigs {
		t.Fatalf("symlink exe upward: got %q want %q", got, exeConfigs)
	}

	// 5. Build-time installed metadata is used when cwd and exe have no configs.
	unlinkedExe := filepath.Join(outside, "kgrun")
	if got := resolveConfigsDirWith("", "", outside, unlinkedExe, installedConfigs); got != installedConfigs {
		t.Fatalf("installed metadata: got %q want %q", got, installedConfigs)
	}

	// 6. Missing installed metadata falls back to relative "configs".
	if got := resolveConfigsDirWith("", "", outside, unlinkedExe, filepath.Join(tmp, "missing-configs")); got != "configs" {
		t.Fatalf("fallback: got %q want configs", got)
	}
}

func TestResolveConfigsDirEnvIntegration(t *testing.T) {
	t.Setenv("KGRUN_CONFIGS_DIR", "/custom/from/env")
	if got := ResolveConfigsDir(""); got != "/custom/from/env" {
		t.Fatalf("got %q want /custom/from/env", got)
	}
	if got := ResolveConfigsDir("/custom/explicit"); got != "/custom/explicit" {
		t.Fatalf("got %q want /custom/explicit", got)
	}
}
