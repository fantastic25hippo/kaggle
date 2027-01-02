package jws_test

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func extractExecShellParts(pyCode string) (script string, exitMarker string, ok bool) {
	const b64Prefix = "base64.b64decode('"
	i := strings.Index(pyCode, b64Prefix)
	if i < 0 {
		return "", "", false
	}
	rest := pyCode[i+len(b64Prefix):]
	j := strings.IndexByte(rest, '\'')
	if j < 0 {
		return "", "", false
	}
	raw, err := base64.StdEncoding.DecodeString(rest[:j])
	if err != nil {
		return "", "", false
	}
	mIdx := strings.Index(pyCode, "__KGRUN_EXIT_")
	if mIdx < 0 {
		return "", "", false
	}
	mEnd := strings.IndexByte(pyCode[mIdx:], ':')
	if mEnd < 0 {
		return "", "", false
	}
	return string(raw), pyCode[mIdx : mIdx+mEnd+1], true
}

func startLoopbackDetachedBenchServer(tb testing.TB, jobDir string, payload []byte, dials *atomic.Int64) (*httptest.Server, *jws.Client) {
	tb.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasPrefix(r.URL.Path, testPath+"/api/kernels/kid-1/channels") {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		dials.Add(1)
		conn, rw, ok := acceptWS(w, r)
		if !ok {
			return
		}
		defer conn.Close()
		rawReq, err := readClientFrame(rw.Reader)
		if err != nil {
			return
		}
		var req struct {
			Header struct {
				MsgID string `json:"msg_id"`
			} `json:"header"`
			Content struct {
				Code string `json:"code"`
			} `json:"content"`
		}
		if err := json.Unmarshal(rawReq, &req); err != nil {
			return
		}
		script, marker, ok := extractExecShellParts(req.Content.Code)
		if !ok {
			return
		}

		var stdout string
		exitCode := 0
		if strings.Contains(script, "setsid") {
			// Deterministic synchronous launch fixture so each RunDetached
			// iteration exercises exactly one active poll tick with real bash.
			_ = os.MkdirAll(jobDir, 0o755)
			_ = os.WriteFile(filepath.Join(jobDir, "job.log"), payload, 0o600)
			_ = os.WriteFile(filepath.Join(jobDir, "job.rc"), []byte("0\n"), 0o600)
			stdout = "KGRUN_PID:4242\nKGRUN_START:111\n"
		} else {
			cmd := exec.Command("bash", "-c", script)
			out, runErr := cmd.CombinedOutput()
			stdout = string(out)
			if runErr != nil {
				if ee, ok := runErr.(*exec.ExitError); ok {
					exitCode = ee.ExitCode()
				} else {
					exitCode = 1
				}
			}
		}

		_ = writeServerTextFrame(conn, jupyterMsg("iopub", "stream", req.Header.MsgID, map[string]any{
			"name": "stdout",
			"text": fmt.Sprintf("%s\n%s%d\n", stdout, marker, exitCode),
		}))
		_ = writeServerTextFrame(conn, jupyterMsg("shell", "execute_reply", req.Header.MsgID, map[string]any{
			"status": "ok",
		}))
		_ = writeServerTextFrame(conn, jupyterMsg("iopub", "status", req.Header.MsgID, map[string]any{
			"execution_state": "idle",
		}))
	}))
	sec, err := secreturl.Parse(srv.URL + testPath)
	if err != nil {
		srv.Close()
		tb.Fatal(err)
	}
	return srv, jws.New(sec, nil)
}

func BenchmarkRunDetachedActivePollTick(b *testing.B) {
	if _, err := exec.LookPath("bash"); err != nil {
		b.Skip("bash not available")
	}
	jobDir := b.TempDir()
	payload := []byte(strings.Repeat("build step output line\n", 180)) // ~4 KiB (< 256 KiB chunk)
	var dials atomic.Int64
	srv, client := startLoopbackDetachedBenchServer(b, jobDir, payload, &dials)
	defer srv.Close()

	// Warm up once before timing.
	res, err := client.RunDetached(context.Background(), "kid-1", "echo warmup", jws.DetachedOptions{
		RemoteTimeout: time.Minute,
		RemoteDir:     jobDir,
		JobID:         "benchwarm",
		PollInterval:  time.Millisecond,
	})
	if err != nil {
		b.Fatal(err)
	}
	if res.Output != string(payload) {
		b.Fatalf("warmup output mismatch: got %d bytes want %d", len(res.Output), len(payload))
	}

	dials.Store(0)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		res, err := client.RunDetached(context.Background(), "kid-1", "echo bench", jws.DetachedOptions{
			RemoteTimeout: time.Minute,
			RemoteDir:     jobDir,
			JobID:         "benchjob",
			PollInterval:  time.Millisecond,
		})
		if err != nil {
			b.Fatal(err)
		}
		if res.Bytes != int64(len(payload)) {
			b.Fatalf("bytes=%d want %d", res.Bytes, len(payload))
		}
	}
	b.StopTimer()

	totalDials := dials.Load()
	b.ReportMetric(float64(totalDials)/float64(b.N), "dials/op")
	b.ReportMetric(float64(totalDials-int64(b.N))/float64(b.N), "poll_dials/tick")
}
