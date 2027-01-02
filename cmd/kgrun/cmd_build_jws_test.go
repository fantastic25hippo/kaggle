package main

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha1"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

const buildTestPath = "/k/87654321/eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..IV01.CT02.TAG03/proxy"

func buildWSAccept(key string) string {
	sum := sha1.Sum([]byte(key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"))
	return base64.StdEncoding.EncodeToString(sum[:])
}

func readBuildClientFrame(br *bufio.Reader) ([]byte, error) {
	var h [14]byte
	if _, err := io.ReadFull(br, h[:2]); err != nil {
		return nil, err
	}
	masked := h[1]&0x80 != 0
	ln := uint64(h[1] & 0x7f)
	if ln == 126 {
		if _, err := io.ReadFull(br, h[2:4]); err != nil {
			return nil, err
		}
		ln = uint64(binary.BigEndian.Uint16(h[2:4]))
	} else if ln == 127 {
		if _, err := io.ReadFull(br, h[2:10]); err != nil {
			return nil, err
		}
		ln = binary.BigEndian.Uint64(h[2:10])
	}
	if masked {
		if _, err := io.ReadFull(br, h[10:14]); err != nil {
			return nil, err
		}
	}
	d := make([]byte, ln)
	if _, err := io.ReadFull(br, d); err != nil {
		return nil, err
	}
	if masked {
		for i := range d {
			d[i] ^= h[10+i%4]
		}
	}
	return d, nil
}

func writeBuildServerTextFrame(w io.Writer, msg any) error {
	p, err := json.Marshal(msg)
	if err != nil {
		return err
	}
	var h [10]byte
	h[0] = 0x81
	hl := 2
	switch {
	case len(p) < 126:
		h[1] = byte(len(p))
	case len(p) <= 0xffff:
		h[1] = 126
		binary.BigEndian.PutUint16(h[2:4], uint16(len(p)))
		hl = 4
	default:
		h[1] = 127
		binary.BigEndian.PutUint64(h[2:10], uint64(len(p)))
		hl = 10
	}
	if _, err := w.Write(h[:hl]); err != nil {
		return err
	}
	_, err = w.Write(p)
	return err
}

func decodeExecShellScript(pyCode string) (script string, marker string) {
	// Extract marker "__KGRUN_EXIT_<hex>:"
	if idx := strings.Index(pyCode, "__KGRUN_EXIT_"); idx >= 0 {
		if end := strings.Index(pyCode[idx:], ":"); end >= 0 {
			marker = pyCode[idx : idx+end+1]
		}
	}
	// Extract base64 script from base64.b64decode('...')
	const prefix = "base64.b64decode('"
	if idx := strings.Index(pyCode, prefix); idx >= 0 {
		rest := pyCode[idx+len(prefix):]
		if end := strings.IndexByte(rest, '\''); end >= 0 {
			if raw, err := base64.StdEncoding.DecodeString(rest[:end]); err == nil {
				script = string(raw)
			}
		}
	}
	return script, marker
}

type fakeJupyterBuildServer struct {
	srv           *httptest.Server
	kernelCreated atomic.Int32
	wsCalls       atomic.Int32
	failKernels   atomic.Bool
	failWS        atomic.Bool
	remoteRC      atomic.Int32
	remoteOutput  string
}

func newFakeJupyterBuildServer(output string, rc int) *fakeJupyterBuildServer {
	s := &fakeJupyterBuildServer{remoteOutput: output}
	s.remoteRC.Store(int32(rc))

	s.srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodGet && r.URL.Path == buildTestPath+"/api/kernels":
			if s.failKernels.Load() {
				w.WriteHeader(http.StatusInternalServerError)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `[]`)
		case r.Method == http.MethodPost && r.URL.Path == buildTestPath+"/api/kernels":
			if s.failKernels.Load() {
				w.WriteHeader(http.StatusInternalServerError)
				return
			}
			s.kernelCreated.Add(1)
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusCreated)
			_, _ = io.WriteString(w, `{"id":"kid-build-1"}`)
		case strings.HasPrefix(r.URL.Path, buildTestPath+"/api/kernels/kid-build-1/channels"):
			if s.failWS.Load() {
				w.WriteHeader(http.StatusInternalServerError)
				return
			}
			s.wsCalls.Add(1)
			hj, ok := w.(http.Hijacker)
			if !ok {
				return
			}
			conn, rw, err := hj.Hijack()
			if err != nil {
				return
			}
			defer conn.Close()
			_, _ = rw.WriteString("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " + buildWSAccept(r.Header.Get("Sec-WebSocket-Key")) + "\r\n\r\n")
			_ = rw.Flush()

			rawReq, err := readBuildClientFrame(rw.Reader)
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
			script, marker := decodeExecShellScript(req.Content.Code)

			var stdout string
			switch {
			case strings.Contains(script, "KGRUN_PID:"):
				stdout = "KGRUN_PID:12345\nKGRUN_START:67890\n"
			case strings.Contains(script, "KGRUN_SIZE:"):
				stdout = fmt.Sprintf("KGRUN_RC:%d\nKGRUN_SIZE:%d\n", s.remoteRC.Load(), len(s.remoteOutput))
			case strings.Contains(script, "tail -c +"):
				stdout = base64.URLEncoding.EncodeToString([]byte(s.remoteOutput)) + "\n"
			default:
				stdout = ""
			}
			if marker != "" {
				stdout += "\n" + marker + "0\n"
			}

			_ = writeBuildServerTextFrame(conn, map[string]any{
				"channel":       "iopub",
				"header":        map[string]any{"msg_type": "stream"},
				"parent_header": map[string]any{"msg_id": req.Header.MsgID},
				"content":       map[string]any{"name": "stdout", "text": stdout},
			})
			_ = writeBuildServerTextFrame(conn, map[string]any{
				"channel":       "shell",
				"header":        map[string]any{"msg_type": "execute_reply"},
				"parent_header": map[string]any{"msg_id": req.Header.MsgID},
				"content":       map[string]any{"status": "ok"},
			})
			_ = writeBuildServerTextFrame(conn, map[string]any{
				"channel":       "iopub",
				"header":        map[string]any{"msg_type": "status"},
				"parent_header": map[string]any{"msg_id": req.Header.MsgID},
				"content":       map[string]any{"execution_state": "idle"},
			})
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	return s
}

func TestJWSDetachedRunnerSuccessAndKernelReuse(t *testing.T) {
	wantOut := "KGRUN_BUILD_OK bin=/tmp/llama.cpp/build/bin/llama-server\n"
	fake := newFakeJupyterBuildServer(wantOut, 0)
	defer fake.srv.Close()

	sec, err := secreturl.Parse(fake.srv.URL + buildTestPath)
	if err != nil {
		t.Fatal(err)
	}
	var stderr bytes.Buffer
	runner := newJWSDetachedRunner(sec, &stderr)

	out, err := runner.RunDetached(context.Background(), "echo ok", 0)
	if err != nil {
		t.Fatalf("first RunDetached failed: %v (stderr=%s)", err, stderr.String())
	}
	if out != wantOut {
		t.Fatalf("out=%q want %q", out, wantOut)
	}
	if fake.kernelCreated.Load() != 1 {
		t.Fatalf("expected 1 kernel creation, got %d", fake.kernelCreated.Load())
	}

	// Second call reuses the cached kernel ID without calling POST /api/kernels again.
	out2, err := runner.RunDetached(context.Background(), "echo again", time.Minute)
	if err != nil {
		t.Fatalf("second RunDetached failed: %v", err)
	}
	if out2 != wantOut {
		t.Fatalf("out2=%q want %q", out2, wantOut)
	}
	if fake.kernelCreated.Load() != 1 {
		t.Fatalf("expected cached kernel reuse (1 creation), got %d", fake.kernelCreated.Load())
	}
	logs := stderr.String()
	for _, want := range []string{"phase=ensure_kernel status=done", "phase=detached_build status=done", "exit_code=0"} {
		if !strings.Contains(logs, want) {
			t.Fatalf("stderr missing %q:\n%s", want, logs)
		}
	}
}

func TestJWSDetachedRunnerNonZeroExitCode(t *testing.T) {
	fake := newFakeJupyterBuildServer("cmake failed\n", 42)
	defer fake.srv.Close()

	sec, err := secreturl.Parse(fake.srv.URL + buildTestPath)
	if err != nil {
		t.Fatal(err)
	}
	var stderr bytes.Buffer
	runner := newJWSDetachedRunner(sec, &stderr)

	out, err := runner.RunDetached(context.Background(), "false", time.Minute)
	if err == nil || !strings.Contains(err.Error(), "remote build script exited 42") {
		t.Fatalf("expected remote exit 42 error, got out=%q err=%v", out, err)
	}
	if out != "cmake failed\n" {
		t.Fatalf("out=%q want %q", out, "cmake failed\n")
	}
}

func TestJWSDetachedRunnerTransportErrorsAndPhaseFail(t *testing.T) {
	t.Run("ensure_kernel_failure", func(t *testing.T) {
		fake := newFakeJupyterBuildServer("", 0)
		fake.failKernels.Store(true)
		defer fake.srv.Close()

		sec, _ := secreturl.Parse(fake.srv.URL + buildTestPath)
		var stderr bytes.Buffer
		runner := newJWSDetachedRunner(sec, &stderr)

		_, err := runner.RunDetached(context.Background(), "echo hi", time.Minute)
		if err == nil {
			t.Fatal("expected error when EnsureKernel fails")
		}
		if !strings.Contains(stderr.String(), "phase=ensure_kernel status=failed") {
			t.Fatalf("expected ensure_kernel phaseFail log, got:\n%s", stderr.String())
		}
	})

	t.Run("detached_build_ws_failure", func(t *testing.T) {
		fake := newFakeJupyterBuildServer("", 0)
		fake.failWS.Store(true)
		defer fake.srv.Close()

		sec, _ := secreturl.Parse(fake.srv.URL + buildTestPath)
		var stderr bytes.Buffer
		runner := newJWSDetachedRunner(sec, &stderr)

		_, err := runner.RunDetached(context.Background(), "echo hi", time.Minute)
		if err == nil {
			t.Fatal("expected error when WS upgrade fails")
		}
		if !strings.Contains(stderr.String(), "phase=detached_build status=failed") {
			t.Fatalf("expected detached_build phaseFail log, got:\n%s", stderr.String())
		}
	})

	t.Run("progressReporter_phaseFail_nil_err", func(t *testing.T) {
		var stderr bytes.Buffer
		p := newProgressReporter(&stderr, nil, "kgrun build")
		p.phaseFail("custom_phase", time.Now(), nil)
		if !strings.Contains(stderr.String(), "phase=custom_phase status=failed duration_ms=") {
			t.Fatalf("unexpected phaseFail(nil) output: %q", stderr.String())
		}
	})
}
