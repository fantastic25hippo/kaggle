package proxy_test

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/proxy"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func TestCachePromptDefaultAndCallerIDSlotPreserved(t *testing.T) {
	bodies := make(chan map[string]any, 16)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var p map[string]any
		_ = json.NewDecoder(r.Body).Decode(&p)
		bodies <- p
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"1","choices":[]}`))
	}))
	defer srv.Close()

	sec, _ := secreturl.Parse(srv.URL + testProxyPath)
	h, err := proxy.New(proxy.Config{Secret: sec})
	if err != nil {
		t.Fatal(err)
	}
	send := func(payload string) map[string]any {
		t.Helper()
		rec := httptest.NewRecorder()
		req := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:18080/v1/chat/completions", strings.NewReader(payload))
		req.Header.Set("Content-Type", "application/json")
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("expected 200, got %d: %s", rec.Code, rec.Body.String())
		}
		select {
		case got := <-bodies:
			return got
		default:
			t.Fatal("no upstream request captured")
			return nil
		}
	}

	// (a) absent cache_prompt defaults to true.
	got := send(`{"model":"m","messages":[{"role":"user","content":"hello"}]}`)
	if got["cache_prompt"] != true {
		t.Fatalf("expected cache_prompt true, got %#v", got["cache_prompt"])
	}

	// (b) explicit cache_prompt false is preserved.
	got = send(`{"model":"m","cache_prompt":false,"messages":[{"role":"user","content":"hello"}]}`)
	if v, ok := got["cache_prompt"].(bool); !ok || v {
		t.Fatalf("expected cache_prompt false preserved, got %#v", got["cache_prompt"])
	}

	// (c) no synthetic id_slot is injected; llama-server LCP scheduler routes natively.
	got = send(`{"model":"m","user":"sess-1","messages":[{"role":"user","content":"same prefix"}]}`)
	if _, ok := got["id_slot"]; ok {
		t.Fatalf("expected no synthetic id_slot, got %#v", got["id_slot"])
	}
	got = send(`{"model":"m","messages":[{"role":"user","content":"same prefix"}]}`)
	if _, ok := got["id_slot"]; ok {
		t.Fatalf("expected no synthetic id_slot for prefix, got %#v", got["id_slot"])
	}

	// explicit caller id_slot is preserved untouched.
	got = send(`{"model":"m","user":"sess-1","id_slot":7,"messages":[]}`)
	if got["id_slot"] != float64(7) {
		t.Fatalf("expected explicit id_slot 7 preserved, got %#v", got["id_slot"])
	}

	// (d) null JSON body passes through without panic.
	if got = send(`null`); got != nil {
		t.Fatalf("expected null body passthrough, got %#v", got)
	}
}
