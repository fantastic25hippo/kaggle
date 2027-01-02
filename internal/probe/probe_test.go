package probe_test

import (
	"context"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/probe"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

const testProbePath = "/k/12345678/eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..IV01.CT02.TAG03/proxy"

func TestProbeErrorClassification(t *testing.T) {
	cases := []struct {
		name      string
		kStatus   int
		hStatus   int
		wantClass string
		wantExp   bool
	}{
		{"all ok", 200, 200, probe.ClassOK, false},
		{"401 expired", 401, 200, probe.ClassSessionExpired, true},
		{"403 expired", 200, 403, probe.ClassSessionExpired, true},
		{"404 expired", 404, 200, probe.ClassSessionExpired, true},
		{"upstream 502", 200, 502, probe.ClassUpstreamUnavailable, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if strings.HasSuffix(r.URL.Path, "/api/kernels") {
					if tc.kStatus == http.StatusOK {
						w.Header().Set("Content-Type", "application/json")
						w.WriteHeader(tc.kStatus)
						_, _ = w.Write([]byte(`[]`))
						return
					}
					w.WriteHeader(tc.kStatus)
					return
				}
				if tc.hStatus == http.StatusOK {
					w.Header().Set("Content-Type", "application/json")
					w.WriteHeader(tc.hStatus)
					_, _ = w.Write([]byte(`{"status":"ok"}`))
					return
				}
				w.WriteHeader(tc.hStatus)
			}))
			defer srv.Close()
			sec, _ := secreturl.Parse(srv.URL + testProbePath)
			rep := probe.Run(context.Background(), sec, sec.HTTPClient(nil, 2*time.Second))
			if rep.Class != tc.wantClass {
				t.Fatalf("Class=%q, want %q (rep=%+v)", rep.Class, tc.wantClass, rep)
			}
			if tc.wantExp && (!rep.Kernels.SessionExpired && !rep.Health.SessionExpired) {
				t.Fatalf("expected SessionExpired=true, got %+v", rep)
			}
		})
	}
}

func TestProbeTransportErrorNotSessionExpired(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {}))
	url := srv.URL + testProbePath
	srv.Close()
	sec, _ := secreturl.Parse(url)
	rep := probe.Run(context.Background(), sec, sec.HTTPClient(nil, time.Second))
	if rep.Class != probe.ClassTransport {
		t.Fatalf("Class=%q, want %q", rep.Class, probe.ClassTransport)
	}
	if rep.Kernels.SessionExpired || rep.Health.SessionExpired {
		t.Fatalf("transport error must not set SessionExpired=true: %+v", rep)
	}
}

func TestRunWithBootEmptyKernelsNoPost(t *testing.T) {
	t.Parallel()
	var postCalls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost {
			postCalls.Add(1)
			w.WriteHeader(http.StatusInternalServerError)
			return
		}
		if strings.HasSuffix(r.URL.Path, "/api/kernels") {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`[]`))
			return
		}
		if strings.HasSuffix(r.URL.Path, "/proxy/8080/health") {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"status":"ok"}`))
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer srv.Close()

	sec, err := secreturl.Parse(srv.URL + testProbePath)
	if err != nil {
		t.Fatal(err)
	}
	hc := sec.HTTPClient(nil, 2*time.Second)
	jc := jws.New(sec, hc)
	rep := probe.RunWithBoot(context.Background(), sec, hc, jc)
	if !rep.OK || rep.Class != probe.ClassOK {
		t.Fatalf("expected OK report, got %+v", rep)
	}
	if rep.Boot != nil {
		t.Fatalf("expected nil Boot when no kernel is running, got %+v", rep.Boot)
	}
	if postCalls.Load() != 0 {
		t.Fatalf("RunWithBoot sent %d POST /api/kernels requests, want 0", postCalls.Load())
	}
}

func TestRunWithBootSurfacesQueryBootStateError(t *testing.T) {
	t.Parallel()
	var postCalls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost {
			postCalls.Add(1)
			w.WriteHeader(http.StatusInternalServerError)
			return
		}
		if strings.HasSuffix(r.URL.Path, "/api/kernels") {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`[{"id":"kid-1"}]`))
			return
		}
		if strings.HasSuffix(r.URL.Path, "/proxy/8080/health") {
			w.WriteHeader(http.StatusOK)
			return
		}
		// Reject WebSocket upgrade on /channels so QueryBootState fails.
		w.WriteHeader(http.StatusBadGateway)
	}))
	defer srv.Close()

	sec, err := secreturl.Parse(srv.URL + testProbePath)
	if err != nil {
		t.Fatal(err)
	}
	hc := sec.HTTPClient(nil, 2*time.Second)
	jc := jws.New(sec, hc)
	rep := probe.RunWithBoot(context.Background(), sec, hc, jc)
	if postCalls.Load() != 0 {
		t.Fatalf("RunWithBoot sent %d POST /api/kernels requests, want 0", postCalls.Load())
	}
	if rep.Boot == nil || rep.Boot.Error == "" {
		t.Fatalf("expected RunWithBoot to surface QueryBootState error in rep.Boot.Error, got %+v", rep.Boot)
	}
	if strings.Contains(rep.Boot.Error, testProbePath) || strings.Contains(rep.Boot.Error, "eyJhbGci") {
		t.Fatalf("secret leaked in Boot.Error: %q", rep.Boot.Error)
	}
}

type trackingBody struct {
	r      io.Reader
	eof    bool
	closed bool
}

func (b *trackingBody) Read(p []byte) (int, error) {
	n, err := b.r.Read(p)
	if err == io.EOF {
		b.eof = true
	}
	return n, err
}

func (b *trackingBody) Close() error {
	b.closed = true
	return nil
}

type rtFunc func(*http.Request) (*http.Response, error)

func (f rtFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestRunDrainsResponseBodies(t *testing.T) {
	t.Parallel()
	sec, err := secreturl.Parse("https://example.invalid" + testProbePath)
	if err != nil {
		t.Fatal(err)
	}

	t.Run("valid ready payloads", func(t *testing.T) {
		var bodies []*trackingBody
		hc := sec.HTTPClient(rtFunc(func(r *http.Request) (*http.Response, error) {
			payload := `{"status":"ok"}`
			if strings.HasSuffix(r.URL.Path, "/api/kernels") {
				payload = `[]`
			}
			tb := &trackingBody{r: strings.NewReader(payload)}
			bodies = append(bodies, tb)
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": []string{"application/json"}},
				Body:       tb,
			}, nil
		}), time.Second)

		rep := probe.Run(context.Background(), sec, hc)
		if !rep.OK || rep.Class != probe.ClassOK {
			t.Fatalf("expected OK report, got %+v", rep)
		}
		if len(bodies) != 2 {
			t.Fatalf("expected 2 responses, got %d", len(bodies))
		}
		for i, tb := range bodies {
			if !tb.eof || !tb.closed {
				t.Fatalf("body %d not drained and closed: eof=%v closed=%v", i, tb.eof, tb.closed)
			}
		}
	})

	t.Run("invalid plain-text payloads rejected and drained", func(t *testing.T) {
		var bodies []*trackingBody
		hc := sec.HTTPClient(rtFunc(func(r *http.Request) (*http.Response, error) {
			tb := &trackingBody{r: strings.NewReader("payload-to-drain")}
			bodies = append(bodies, tb)
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": []string{"text/plain"}},
				Body:       tb,
			}, nil
		}), time.Second)

		rep := probe.Run(context.Background(), sec, hc)
		if rep.OK || rep.Kernels.OK || rep.Health.OK {
			t.Fatalf("expected invalid plain-text responses to fail probe, got %+v", rep)
		}
		if rep.Class != probe.ClassUpstreamUnavailable {
			t.Fatalf("expected Class=%q, got %q (rep=%+v)", probe.ClassUpstreamUnavailable, rep.Class, rep)
		}
		if rep.Kernels.Error == "" || rep.Health.Error == "" {
			t.Fatalf("expected descriptive errors for rejected responses, got %+v", rep)
		}
		if len(bodies) != 2 {
			t.Fatalf("expected 2 responses, got %d", len(bodies))
		}
		for i, tb := range bodies {
			if !tb.eof || !tb.closed {
				t.Fatalf("body %d not drained and closed: eof=%v closed=%v", i, tb.eof, tb.closed)
			}
		}
	})
}

func TestProbeSemanticValidation(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name      string
		kCT       string
		kBody     string
		hCT       string
		hBody     string
		wantOK    bool
		wantKOK   bool
		wantHOK   bool
		wantClass string
	}{
		{
			name:      "valid kernels array and status ok",
			kCT:       "application/json",
			kBody:     `[{"id":"k1"}]`,
			hCT:       "application/json",
			hBody:     `{"status":"ok"}`,
			wantOK:    true,
			wantKOK:   true,
			wantHOK:   true,
			wantClass: probe.ClassOK,
		},
		{
			name:      "valid empty kernels array and ok true",
			kCT:       "application/json; charset=utf-8",
			kBody:     `[]`,
			hCT:       "application/json; charset=utf-8",
			hBody:     `{"ok":true}`,
			wantOK:    true,
			wantKOK:   true,
			wantHOK:   true,
			wantClass: probe.ClassOK,
		},
		{
			name:      "health loading model rejected",
			kCT:       "application/json",
			kBody:     `[]`,
			hCT:       "application/json",
			hBody:     `{"status":"loading model"}`,
			wantOK:    false,
			wantKOK:   true,
			wantHOK:   false,
			wantClass: probe.ClassUpstreamUnavailable,
		},
		{
			name:      "health error json rejected",
			kCT:       "application/json",
			kBody:     `[]`,
			hCT:       "application/json",
			hBody:     `{"status":"error"}`,
			wantOK:    false,
			wantKOK:   true,
			wantHOK:   false,
			wantClass: probe.ClassUpstreamUnavailable,
		},
		{
			name:      "health empty object rejected",
			kCT:       "application/json",
			kBody:     `[]`,
			hCT:       "application/json",
			hBody:     `{}`,
			wantOK:    false,
			wantKOK:   true,
			wantHOK:   false,
			wantClass: probe.ClassUpstreamUnavailable,
		},
		{
			name:      "health html interstitial triggers session expired",
			kCT:       "application/json",
			kBody:     `[]`,
			hCT:       "text/html; charset=utf-8",
			hBody:     `<html>interstitial</html>`,
			wantOK:    false,
			wantKOK:   true,
			wantHOK:   false,
			wantClass: probe.ClassSessionExpired,
		},
		{
			name:      "kernels object instead of array rejected",
			kCT:       "application/json",
			kBody:     `{}`,
			hCT:       "application/json",
			hBody:     `{"status":"ok"}`,
			wantOK:    false,
			wantKOK:   false,
			wantHOK:   true,
			wantClass: probe.ClassUpstreamUnavailable,
		},
		{
			name:      "kernels plain text rejected",
			kCT:       "text/plain",
			kBody:     `[]`,
			hCT:       "application/json",
			hBody:     `{"status":"ok"}`,
			wantOK:    false,
			wantKOK:   false,
			wantHOK:   true,
			wantClass: probe.ClassUpstreamUnavailable,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if strings.HasSuffix(r.URL.Path, "/api/kernels") {
					if tc.kCT != "" {
						w.Header().Set("Content-Type", tc.kCT)
					}
					w.WriteHeader(http.StatusOK)
					_, _ = fmt.Fprint(w, tc.kBody)
					return
				}
				if tc.hCT != "" {
					w.Header().Set("Content-Type", tc.hCT)
				}
				w.WriteHeader(http.StatusOK)
				_, _ = fmt.Fprint(w, tc.hBody)
			}))
			defer srv.Close()

			sec, err := secreturl.Parse(srv.URL + testProbePath)
			if err != nil {
				t.Fatal(err)
			}
			rep := probe.Run(context.Background(), sec, sec.HTTPClient(nil, 2*time.Second))
			if rep.OK != tc.wantOK || rep.Kernels.OK != tc.wantKOK || rep.Health.OK != tc.wantHOK {
				t.Fatalf("got OK=%v Kernels.OK=%v Health.OK=%v, want %v/%v/%v (rep=%+v)",
					rep.OK, rep.Kernels.OK, rep.Health.OK, tc.wantOK, tc.wantKOK, tc.wantHOK, rep)
			}
			if rep.Class != tc.wantClass {
				t.Fatalf("Class=%q, want %q (rep=%+v)", rep.Class, tc.wantClass, rep)
			}
		})
	}
}

func TestProbeReusesConnectionAcrossChecks(t *testing.T) {
	var newConns atomic.Int64
	var kernelsHits, healthHits atomic.Int64
	srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch {
		case strings.HasSuffix(r.URL.Path, "/api/kernels"):
			kernelsHits.Add(1)
			w.WriteHeader(http.StatusOK)
			_, _ = fmt.Fprint(w, `[{"id":"kernel-1","name":"python3","execution_state":"idle"}]`)
		case strings.HasSuffix(r.URL.Path, "/proxy/8080/health"):
			healthHits.Add(1)
			w.WriteHeader(http.StatusOK)
			_, _ = fmt.Fprint(w, `{"status":"ok"}`)
		default:
			http.NotFound(w, r)
		}
	}))
	srv.Config.ConnState = func(_ net.Conn, state http.ConnState) {
		if state == http.StateNew {
			newConns.Add(1)
		}
	}
	srv.Start()
	defer srv.Close()

	sec, err := secreturl.Parse(srv.URL + testProbePath)
	if err != nil {
		t.Fatalf("secreturl.Parse failed: %v", err)
	}
	client := sec.HTTPClient(nil, 2*time.Second)
	defer client.CloseIdleConnections()

	rep := probe.Run(context.Background(), sec, client)
	if !rep.OK || rep.Class != probe.ClassOK {
		t.Fatalf("expected probe OK, got %+v", rep)
	}
	if kernelsHits.Load() != 1 || healthHits.Load() != 1 {
		t.Fatalf("expected 1 hit each, got kernels=%d health=%d", kernelsHits.Load(), healthHits.Load())
	}
	if got := newConns.Load(); got != 1 {
		t.Fatalf("probe.Run opened %d HTTP connections across /api/kernels and /proxy/8080/health, want 1", got)
	}
}
