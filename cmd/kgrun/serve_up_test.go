package main

import (
	"bytes"
	"context"
	"errors"
	"net/http"
	"reflect"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/keepalive"
	"github.com/fantastic25hippo/kaggle/internal/plan"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func TestModelAliasFlag(t *testing.T) {
	var f modelAliasFlag
	if err := f.Set("prov/m1=served-1"); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if err := f.Set("m1=served-1"); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got := f.String(); got != "m1=served-1,prov/m1=served-1" {
		t.Fatalf("String()=%q, want sorted pairs", got)
	}
	for _, bad := range []string{"", "noequals", "=target", "alias=", " = "} {
		var bf modelAliasFlag
		if err := bf.Set(bad); err == nil {
			t.Fatalf("expected error for invalid alias %q", bad)
		}
	}
}

func TestDeriveModelAliasesAndBuildServeArgs(t *testing.T) {
	bundle := &config.Bundle{
		Defaults: config.Defaults{ProviderID: "custom-prov"},
		Models: map[string]config.Model{
			"cartridge-id": {
				ID:            "cartridge-id",
				DisplayName:   "Cartridge Display",
				ServedModelID: "served-id",
			},
		},
	}
	rp := &plan.RunPlan{
		ModelID:       "cartridge-id",
		ServedModelID: "served-id",
	}

	served, aliases := deriveModelAliases(bundle, rp)
	if served != "served-id" {
		t.Fatalf("served=%q want served-id", served)
	}
	wantAliases := map[string]string{
		"cartridge-id":             "served-id",
		"Cartridge Display":        "served-id",
		"custom-prov/cartridge-id": "served-id",
		"custom-prov/served-id":    "served-id",
	}
	if !reflect.DeepEqual(aliases, wantAliases) {
		t.Fatalf("aliases=%v want %v", aliases, wantAliases)
	}

	gotArgs := buildServeArgs("127.0.0.1:18080", served, aliases)
	wantArgs := []string{
		"serve", "--read-stdin", "--listen", "127.0.0.1:18080",
		"--served-model", "served-id",
		"--model-alias", "Cartridge Display=served-id",
		"--model-alias", "cartridge-id=served-id",
		"--model-alias", "custom-prov/cartridge-id=served-id",
		"--model-alias", "custom-prov/served-id=served-id",
	}
	if !reflect.DeepEqual(gotArgs, wantArgs) {
		t.Fatalf("buildServeArgs=%q want %q", gotArgs, wantArgs)
	}

	// Nil plan produces minimal serve args (preserving --skip-bootstrap behavior).
	servedNil, aliasesNil := deriveModelAliases(bundle, nil)
	if servedNil != "" || aliasesNil != nil {
		t.Fatalf("nil plan: got (%q, %v), want empty", servedNil, aliasesNil)
	}
	minArgs := buildServeArgs("127.0.0.1:18080", servedNil, aliasesNil)
	if !reflect.DeepEqual(minArgs, []string{"serve", "--read-stdin", "--listen", "127.0.0.1:18080"}) {
		t.Fatalf("minimal args=%q", minArgs)
	}
}

func TestKeepAliveCallbackLogsScrubbedWarningsAndHints(t *testing.T) {
	jwe := "fake" + "KeepAliveJwe" + ".seg1.seg2.seg3"
	rawURL := "https://kkb-production.jupyter-proxy.kaggle.net/k/424242/" + jwe + "/proxy"
	sec, err := secreturl.Parse(rawURL)
	if err != nil {
		t.Fatal(err)
	}

	var buf bytes.Buffer
	cb := newKeepAliveCallback(sec, newLogger(&buf))

	// Healthy ping and context.Canceled stay silent.
	cb(http.StatusOK, nil)
	cb(0, context.Canceled)
	if buf.Len() != 0 {
		t.Fatalf("expected silent callback on healthy/canceled, got %q", buf.String())
	}

	// Expired session logs warning with recovery hints.
	cb(http.StatusUnauthorized, keepalive.ErrSessionExpired)
	expiredLog := buf.String()
	for _, want := range []string{"level=WARN", "event=keepalive_session_expired", "status=401", "kgrun save-url", "kgrun up --from-clipboard"} {
		if !strings.Contains(expiredLog, want) {
			t.Fatalf("expired log missing %q: %q", want, expiredLog)
		}
	}

	// Transport error logs scrubbed warning with recovery hints and zero raw URL/JWE.
	buf.Reset()
	cb(0, errors.New("dial tcp failed for "+rawURL))
	errLog := buf.String()
	for _, want := range []string{"level=WARN", "event=keepalive_error", "kgrun status", "kgrun up --from-clipboard", secreturl.Redacted} {
		if !strings.Contains(errLog, want) {
			t.Fatalf("transport error log missing %q: %q", want, errLog)
		}
	}
	if strings.Contains(errLog, jwe) || strings.Contains(errLog, rawURL) {
		t.Fatalf("transport error log leaked secret: %q", errLog)
	}
}
