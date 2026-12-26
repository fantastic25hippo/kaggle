package probe_test

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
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
