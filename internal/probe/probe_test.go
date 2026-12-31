package probe_test

import (
	"context"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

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
					w.WriteHeader(tc.kStatus)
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
