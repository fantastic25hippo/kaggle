package tests

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func TestRuntimeURLFileSecurity(t *testing.T) {
	t.Setenv("KGRUN_URL_FILE", "")
	t.Setenv("XDG_RUNTIME_DIR", "")
	if got := secreturl.RuntimeURLPath(); got != "" {
		t.Fatalf("expected empty RuntimeURLPath, got %q", got)
	}
	t.Setenv("XDG_RUNTIME_DIR", "/run/user/1000")
	if got, want := secreturl.RuntimeURLPath(), filepath.Join("/run/user/1000", "kgrun.url"); got != want {
		t.Fatalf("RuntimeURLPath=%q, want %q", got, want)
	}
	t.Setenv("KGRUN_URL_FILE", "/custom/override.url")
	if got := secreturl.RuntimeURLPath(); got != "/custom/override.url" {
		t.Fatalf("RuntimeURLPath override=%q", got)
	}

	u, err := secreturl.Parse(sentinelURL)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	path := filepath.Join(dir, "kgrun.url")
	if err := secreturl.SaveFile(path, u); err != nil {
		t.Fatalf("SaveFile: %v", err)
	}
	fi, err := os.Lstat(path)
	if err != nil {
		t.Fatal(err)
	}
	if fi.Mode().Perm() != 0600 {
		t.Fatalf("expected 0600 perms, got %o", fi.Mode().Perm())
	}
	loaded, err := secreturl.LoadFile(path)
	if err != nil {
		t.Fatalf("LoadFile: %v", err)
	}
	assertNoLeak(t, "loaded String()", loaded.String())

	// Bad permissions rejected on read
	if err := os.Chmod(path, 0644); err != nil {
		t.Fatal(err)
	}
	if _, err := secreturl.LoadFile(path); err == nil {
		t.Fatalf("expected 0644 file to be rejected on LoadFile")
	} else {
		assertNoLeak(t, "bad perms error", err.Error())
	}
	_ = os.Chmod(path, 0600)

	// Symlink rejected on both read and write
	target := filepath.Join(dir, "real.url")
	if err := os.WriteFile(target, []byte(sentinelURL+"\n"), 0600); err != nil {
		t.Fatal(err)
	}
	sym := filepath.Join(dir, "sym.url")
	if err := os.Symlink(target, sym); err != nil {
		t.Fatal(err)
	}
	if _, err := secreturl.LoadFile(sym); err == nil {
		t.Fatalf("expected symlink rejected on LoadFile")
	} else {
		assertNoLeak(t, "symlink load error", err.Error())
	}
	if err := secreturl.SaveFile(sym, u); err == nil {
		t.Fatalf("expected symlink rejected on SaveFile")
	} else {
		assertNoLeak(t, "symlink save error", err.Error())
	}
	if err := secreturl.SaveFile(path, nil); err == nil {
		t.Fatalf("expected nil SecretURL rejected on SaveFile")
	}
}

func TestValidateLoopbackListen(t *testing.T) {
	t.Parallel()
	accept := []string{"127.0.0.1:18080", "127.0.0.1:0", "[::1]:18080"}
	for _, addr := range accept {
		if err := secreturl.ValidateLoopbackListen(addr); err != nil {
			t.Fatalf("expected %q accepted, got %v", addr, err)
		}
	}
	reject := []string{
		":18080",
		"0.0.0.0:18080",
		"[::]:18080",
		"192.168.1.5:18080",
		"localhost:18080",
		"127.0.0.1:99999",
		"127.0.0.1:-1",
		"127.0.0.1:abc",
		"127.0.0.1",
	}
	for _, addr := range reject {
		if err := secreturl.ValidateLoopbackListen(addr); err == nil {
			t.Fatalf("expected %q rejected", addr)
		}
	}
}
