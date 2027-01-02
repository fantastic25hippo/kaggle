package config_test

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/config"
)

func TestSyncPiProxyListenAndBearerAuth(t *testing.T) {
	cfg := t.TempDir()
	writeSyncPiConfigs(t, cfg)
	target := filepath.Join(t.TempDir(), "models.json")

	// Reject non-loopback listen before touching existing file or creating backups.
	initial := []byte("{\"providers\":{\"keep\":{\"baseUrl\":\"https://keep.invalid/v1\",\"apiKey\":\"placeholder-keep\",\"api\":\"openai-completions\",\"models\":[]}}}\n")
	if err := os.WriteFile(target, initial, 0o600); err != nil {
		t.Fatal(err)
	}
	for _, bad := range []string{"0.0.0.0:18080", "localhost:18080", "10.0.0.1:18080"} {
		if _, err := config.SyncPi(config.SyncPiOptions{
			ConfigsDir:  cfg,
			ModelsFile:  target,
			ProxyListen: bad,
			Now:         fixedNow,
		}); err == nil {
			t.Fatalf("expected rejection for ProxyListen %q", bad)
		}
		got, _ := os.ReadFile(target)
		if !bytes.Equal(got, initial) {
			t.Fatalf("rejected ProxyListen %q modified target", bad)
		}
		if baks, _ := filepath.Glob(target + ".bak.*"); len(baks) != 0 {
			t.Fatalf("rejected ProxyListen %q created backups: %v", bad, baks)
		}
	}

	// Sync with custom loopback listen and BearerAuth: true.
	t1 := func() time.Time { return time.Date(2026, 12, 30, 2, 0, 0, 0, time.UTC) }
	authOpts := config.SyncPiOptions{
		ConfigsDir:  cfg,
		ModelsFile:  target,
		ProxyListen: "127.0.0.1:19090",
		BearerAuth:  true,
		Now:         t1,
	}
	res, err := config.SyncPi(authOpts)
	if err != nil {
		t.Fatalf("SyncPi auth: %v", err)
	}
	if len(res.Targets) != 1 || res.Targets[0].Status != "updated" {
		t.Fatalf("targets=%+v want updated", res.Targets)
	}
	hasWarn := false
	for _, w := range res.Warnings {
		if strings.Contains(w, "KGRUN_BEARER_TOKEN") {
			hasWarn = true
		}
	}
	if !hasWarn {
		t.Fatalf("expected KGRUN_BEARER_TOKEN warning, got %v", res.Warnings)
	}
	p, _ := readSyncProvider(t, target)
	pm := p.(map[string]any)
	if pm["baseUrl"] != "http://127.0.0.1:19090/v1" || pm["apiKey"] != "KGRUN_BEARER_TOKEN" || pm["authHeader"] != true {
		t.Fatalf("unexpected auth provider: %#v", pm)
	}

	// Idempotent re-sync with same ProxyListen and BearerAuth.
	t2 := func() time.Time { return time.Date(2026, 12, 30, 2, 0, 1, 0, time.UTC) }
	authOpts.Now = t2
	res2, err := config.SyncPi(authOpts)
	if err != nil {
		t.Fatalf("SyncPi auth idempotent: %v", err)
	}
	if len(res2.Targets) != 1 || res2.Targets[0].Status != "up-to-date" {
		t.Fatalf("idempotent targets=%+v", res2.Targets)
	}
	if baks, _ := filepath.Glob(target + ".bak.*"); len(baks) != 1 {
		t.Fatalf("expected 1 backup after idempotent re-sync, got %v", baks)
	}

	// Transition back to unauthenticated updates models.json cleanly.
	t3 := func() time.Time { return time.Date(2026, 12, 30, 2, 0, 2, 0, time.UTC) }
	res3, err := config.SyncPi(config.SyncPiOptions{
		ConfigsDir:  cfg,
		ModelsFile:  target,
		ProxyListen: "127.0.0.1:19090",
		BearerAuth:  false,
		Now:         t3,
	})
	if err != nil {
		t.Fatalf("SyncPi unauth transition: %v", err)
	}
	if len(res3.Targets) != 1 || res3.Targets[0].Status != "updated" {
		t.Fatalf("unauth transition targets=%+v", res3.Targets)
	}
	if len(res3.Warnings) != 0 {
		t.Fatalf("expected no warnings when BearerAuth=false, got %v", res3.Warnings)
	}
	p3, _ := readSyncProvider(t, target)
	pm3 := p3.(map[string]any)
	if pm3["baseUrl"] != "http://127.0.0.1:19090/v1" || pm3["apiKey"] != "kgrun-local" || pm3["authHeader"] != false {
		t.Fatalf("unexpected unauth provider: %#v", pm3)
	}
}
