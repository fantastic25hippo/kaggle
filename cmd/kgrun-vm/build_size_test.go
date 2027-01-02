package main

import (
	"bytes"
	"compress/gzip"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

// TestStaticBinarySizeGate builds cmd/kgrun-vm exactly as the
// Makefile does (CGO_ENABLED=0 linux/amd64, -ldflags="-s -w") and
// asserts the gzipped binary is <= 4 MiB.
func TestStaticBinarySizeGate(t *testing.T) {
	root, err := filepath.Abs("../..")
	if err != nil {
		t.Fatal(err)
	}
	bin := filepath.Join(t.TempDir(), "kgrun-vm")
	cmd := exec.Command("go", "build", "-ldflags=-s -w", "-o", bin, "./cmd/kgrun-vm")
	cmd.Dir = root
	cmd.Env = append(os.Environ(), "CGO_ENABLED=0", "GOOS=linux", "GOARCH=amd64")
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("static build failed: %v\n%s", err, out)
	}
	f, err := os.Open(bin)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close() //nolint:errcheck // best-effort close of read-only test binary
	var gz bytes.Buffer
	gw := gzip.NewWriter(&gz)
	if _, err := io.Copy(gw, f); err != nil {
		t.Fatal(err)
	}
	if err := gw.Close(); err != nil {
		t.Fatal(err)
	}
	if gz.Len() > 4<<20 {
		t.Fatalf("gzipped kgrun-vm = %d bytes, want <= %d (4 MiB)", gz.Len(), 4<<20)
	}
	t.Logf("gzipped kgrun-vm = %d bytes (<= 4 MiB)", gz.Len())
}
