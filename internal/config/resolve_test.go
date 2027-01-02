package config

import (
	"os"
	"path/filepath"
	"strings"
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

	// 1. Explicit flag wins over env, exe, installed.
	if got, err := resolveConfigsDirWith("/explicit/cfg", "/env/cfg", exePath, installedConfigs); err != nil || got != "/explicit/cfg" {
		t.Fatalf("explicit: got (%q, %v)", got, err)
	}

	// 2. KGRUN_CONFIGS_DIR wins over exe, installed.
	if got, err := resolveConfigsDirWith("", "/env/cfg", exePath, installedConfigs); err != nil || got != "/env/cfg" {
		t.Fatalf("env: got (%q, %v)", got, err)
	}

	// 3a. Upward search from executable path wins over installed metadata.
	if got, err := resolveConfigsDirWith("", "", exePath, installedConfigs); err != nil || got != exeConfigs {
		t.Fatalf("exe upward: got (%q, %v) want %q", got, err, exeConfigs)
	}

	// 3b. Symlinked executable resolves to real repo upward.
	if got, err := resolveConfigsDirWith("", "", symlinkExe, installedConfigs); err != nil || got != exeConfigs {
		t.Fatalf("symlink exe upward: got (%q, %v) want %q", got, err, exeConfigs)
	}

	// 4. Build-time installed metadata is used when exe has no adjacent configs.
	unlinkedExe := filepath.Join(outside, "kgrun")
	if got, err := resolveConfigsDirWith("", "", unlinkedExe, installedConfigs); err != nil || got != installedConfigs {
		t.Fatalf("installed metadata: got (%q, %v) want %q", got, err, installedConfigs)
	}

	// 5. Missing exe-adjacent and missing installed metadata fails closed with actionable error.
	if got, err := resolveConfigsDirWith("", "", unlinkedExe, filepath.Join(tmp, "missing-configs")); err == nil || got != "" {
		t.Fatalf("missing configs: got (%q, %v), want error", got, err)
	} else if !strings.Contains(err.Error(), "--configs-dir") || !strings.Contains(err.Error(), "KGRUN_CONFIGS_DIR") {
		t.Fatalf("error should direct user to --configs-dir or KGRUN_CONFIGS_DIR, got: %v", err)
	}
}

func TestResolveConfigsDirIgnoresUntrustedCWD(t *testing.T) {
	tmp := t.TempDir()
	untrustedRepo := filepath.Join(tmp, "untrusted-repo")
	writeFakeDefaults(t, filepath.Join(untrustedRepo, "configs"))
	untrustedNested := filepath.Join(untrustedRepo, "src", "nested")
	if err := os.MkdirAll(untrustedNested, 0o755); err != nil {
		t.Fatal(err)
	}

	installedConfigs := filepath.Join(tmp, "installed", "configs")
	writeFakeDefaults(t, installedConfigs)

	origWD, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Chdir(untrustedNested); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chdir(origWD) })

	origInstalled := InstalledConfigsDir
	t.Cleanup(func() { InstalledConfigsDir = origInstalled })
	t.Setenv("KGRUN_CONFIGS_DIR", "")

	// Untrusted CWD must never override InstalledConfigsDir.
	InstalledConfigsDir = installedConfigs
	got, err := ResolveConfigsDir("")
	if err != nil || got != installedConfigs {
		t.Fatalf("with InstalledConfigsDir: got (%q, %v) want %q", got, err, installedConfigs)
	}

	// Without exe-adjacent configs or InstalledConfigsDir, untrusted CWD must not be used.
	InstalledConfigsDir = ""
	if got, err := ResolveConfigsDir(""); err == nil || got != "" {
		t.Fatalf("without InstalledConfigsDir: got (%q, %v), want error", got, err)
	} else if !strings.Contains(err.Error(), "--configs-dir") || !strings.Contains(err.Error(), "KGRUN_CONFIGS_DIR") {
		t.Fatalf("unexpected error: %v", err)
	}
}

func TestResolveConfigsDirEnvIntegration(t *testing.T) {
	t.Setenv("KGRUN_CONFIGS_DIR", "/custom/from/env")
	if got, err := ResolveConfigsDir(""); err != nil || got != "/custom/from/env" {
		t.Fatalf("got (%q, %v) want /custom/from/env", got, err)
	}
	if got, err := ResolveConfigsDir("/custom/explicit"); err != nil || got != "/custom/explicit" {
		t.Fatalf("got (%q, %v) want /custom/explicit", got, err)
	}
}
