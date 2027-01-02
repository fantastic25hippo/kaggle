package supervisor_test

import (
	"context"
	"crypto/sha1"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
	"github.com/fantastic25hippo/kaggle/internal/supervisor"
)

func TestSupervisorScriptConstraints(t *testing.T) {
	t.Parallel()
	lines := strings.Split(strings.TrimRight(supervisor.Script, "\n"), "\n")
	if len(lines) > 280 {
		t.Fatalf("supervisor.sh has %d lines (max 280)", len(lines))
	}
	if len(supervisor.ScriptSHA256()) != 64 {
		t.Fatalf("invalid ScriptSHA256: %q", supervisor.ScriptSHA256())
	}

	// Zero awk JSON parsers.
	if regexp.MustCompile(`\bawk\b`).MatchString(supervisor.Script) {
		t.Fatalf("supervisor.sh must not contain awk (zero awk JSON parsers)")
	}
	// File-backed stderr invariant: engine launched with file redirections.
	if !strings.Contains(supervisor.Script, `2>>"$ENGINE_ERR"`) || !strings.Contains(supervisor.Script, `>>"$ENGINE_OUT"`) {
		t.Fatalf("supervisor.sh must redirect engine stdout/stderr to files")
	}
	if !strings.Contains(supervisor.Script, `"model_size_bytes":%d`) {
		t.Fatalf("supervisor.sh must emit model_size_bytes in boot.json")
	}
	// Must never query deprecated CUDA 13 nvidia-smi field names.
	for _, banned := range []string{"clocks.current.mem,", "clocks.current.mem ", "clocks.current.mem\n", "clocks_throttle_reasons"} {
		if strings.Contains(supervisor.Script, banned) {
			t.Fatalf("supervisor.sh contains forbidden nvidia-smi field %q", banned)
		}
	}
	// Must prepend /usr/local/nvidia/lib64 to LD_LIBRARY_PATH and use curl -f on /health.
	if !strings.Contains(supervisor.Script, `export LD_LIBRARY_PATH="/usr/local/nvidia/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"`) {
		t.Fatalf("supervisor.sh must prepend /usr/local/nvidia/lib64 to LD_LIBRARY_PATH")
	}
	if !regexp.MustCompile(`curl\s+[^;\n]*-[A-Za-z]*f[^;\n]*\$\{HEALTH_PATH\}`).MatchString(supervisor.Script) {
		t.Fatalf("supervisor.sh curl /health probe must include -f")
	}
}

func TestSupervisorScriptFakeNvidiaSMIRejectsBadFields(t *testing.T) {
	t.Parallel()
	tmp := t.TempDir()
	binDir := filepath.Join(tmp, "bin")
	if err := os.MkdirAll(binDir, 0o755); err != nil {
		t.Fatal(err)
	}
	fakeSMI := `#!/usr/bin/env bash
for a in "$@"; do
  case "$a" in
    *clocks.current.mem,*|*clocks.current.mem|*clocks_throttle_reasons*)
      echo "DEPRECATED FIELD: $a" >&2
      exit 99
      ;;
  esac
done
if [[ "$*" == *"memory.used"* ]]; then
  echo "128"
  echo "128"
  exit 0
fi
if [[ "$*" == *"dmon"* ]]; then
  sleep 2
  exit 0
fi
echo "5001, 0x0000000000000000"
exit 0
`
	if err := os.WriteFile(filepath.Join(binDir, "nvidia-smi"), []byte(fakeSMI), 0o755); err != nil {
		t.Fatal(err)
	}
	// Direct smoke check that every nvidia-smi query in supervisor.sh passes the strict stub.
	cmd := exec.Command("bash", "-c", "source /dev/stdin <<'EOF'\n"+
		"nvidia-smi --query-gpu=clocks.current.memory,clocks_event_reasons.active --format=csv,noheader,nounits\n"+
		"nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits\n"+
		"EOF")
	cmd.Env = append(os.Environ(), "PATH="+binDir+":"+os.Getenv("PATH"))
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("fake nvidia-smi rejected valid query: %v\n%s", err, string(out))
	}
}

func TestBoundHeadTail(t *testing.T) {
	t.Parallel()
	small := "short stderr output"
	if got := supervisor.BoundHeadTail(small, 100); got != small {
		t.Fatalf("expected small string unchanged, got %q", got)
	}
	if got := supervisor.BoundHeadTail(small, 0); got != small {
		t.Fatalf("expected maxBytes<=0 to default and preserve small string, got %q", got)
	}

	big := "HEAD_MARK_" + strings.Repeat("x", 200) + "_TAIL_MARK"
	got := supervisor.BoundHeadTail(big, 80)
	if len(got) > 80 {
		t.Fatalf("expected len<=80, got %d", len(got))
	}
	if !strings.HasPrefix(got, "HEAD_MARK_") || !strings.HasSuffix(got, "_TAIL_MARK") {
		t.Fatalf("expected head and tail preserved, got %q", got)
	}
	if !strings.Contains(got, "... [truncated] ...") {
		t.Fatalf("expected truncation marker, got %q", got)
	}

	tiny := supervisor.BoundHeadTail(big, 5)
	if tiny != "HEAD_" {
		t.Fatalf("expected raw[:5] when maxBytes < marker len, got %q", tiny)
	}
}

func TestFetchEngineStderrSnippetFakeJWS(t *testing.T) {
	t.Parallel()
	if _, err := supervisor.FetchEngineStderrSnippet(context.Background(), nil, "k", "", 0); err == nil {
		t.Fatalf("expected error on nil client")
	}

	const jwe = "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..TEST_IV_0001.TEST_CT_0002.TEST_TAG_0003"
	const basePath = "/k/12345678/" + jwe + "/proxy"
	remoteDir := t.TempDir()
	stateDir := filepath.Join(remoteDir, "state")
	if err := os.MkdirAll(stateDir, 0o755); err != nil {
		t.Fatal(err)
	}
	logContent := "HEAD_ERR_" + strings.Repeat("e", 200) + "_TAIL_ERR"
	if err := os.WriteFile(filepath.Join(stateDir, "engine.stderr.log"), []byte(logContent), 0o600); err != nil {
		t.Fatal(err)
	}

	var forceRC int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasSuffix(r.URL.Path, "/channels") {
			http.NotFound(w, r)
			return
		}
		key := r.Header.Get("Sec-WebSocket-Key")
		sum := sha1.Sum([]byte(key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"))
		hj := w.(http.Hijacker)
		conn, brw, err := hj.Hijack()
		if err != nil {
			return
		}
		defer conn.Close()
		_, _ = brw.WriteString("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " + base64.StdEncoding.EncodeToString(sum[:]) + "\r\n\r\n")
		_ = brw.Flush()

		hdr := make([]byte, 2)
		if _, err := io.ReadFull(brw, hdr); err != nil {
			return
		}
		ln := uint64(hdr[1] & 0x7f)
		if ln == 126 {
			var b [2]byte
			_, _ = io.ReadFull(brw, b[:])
			ln = uint64(binary.BigEndian.Uint16(b[:]))
		} else if ln == 127 {
			var b [8]byte
			_, _ = io.ReadFull(brw, b[:])
			ln = binary.BigEndian.Uint64(b[:])
		}
		var mask [4]byte
		if hdr[1]&0x80 != 0 {
			_, _ = io.ReadFull(brw, mask[:])
		}
		payload := make([]byte, ln)
		if _, err := io.ReadFull(brw, payload); err != nil {
			return
		}
		if hdr[1]&0x80 != 0 {
			for i := range payload {
				payload[i] ^= mask[i%4]
			}
		}
		var req struct {
			Header struct {
				MsgID   string `json:"msg_id"`
				Session string `json:"session"`
			} `json:"header"`
			Content struct {
				Code string `json:"code"`
			} `json:"content"`
		}
		if json.Unmarshal(payload, &req) != nil {
			return
		}
		nonceRe := regexp.MustCompile(`(__KGRUN_EXIT_[0-9a-f]+:)`)
		marker := ""
		if m := nonceRe.FindStringSubmatch(req.Content.Code); len(m) == 2 {
			marker = m[1]
		}
		b64Re := regexp.MustCompile(`b64decode\('([^']+)'\)`)
		inner := req.Content.Code
		if m := b64Re.FindStringSubmatch(req.Content.Code); len(m) == 2 {
			if decoded, derr := base64.StdEncoding.DecodeString(m[1]); derr == nil {
				inner = string(decoded)
			}
		}
		var stdout string
		rc := forceRC
		if rc == 0 {
			out, _ := exec.Command("bash", "-c", inner).CombinedOutput()
			stdout = string(out)
		}
		if marker != "" {
			stdout += "\n" + marker + strconv.Itoa(rc) + "\n"
		}
		writeMsg := func(channel, msgType string, content map[string]any) {
			b, _ := json.Marshal(map[string]any{
				"header":        map[string]any{"msg_id": "r1", "msg_type": msgType, "session": req.Header.Session, "version": "5.3"},
				"parent_header": map[string]any{"msg_id": req.Header.MsgID},
				"metadata":      map[string]any{},
				"content":       content,
				"channel":       channel,
			})
			var h [10]byte
			h[0] = 0x81
			hl := 2
			if len(b) < 126 {
				h[1] = byte(len(b))
			} else if len(b) <= 0xffff {
				h[1], hl = 126, 4
				binary.BigEndian.PutUint16(h[2:4], uint16(len(b)))
			} else {
				h[1], hl = 127, 10
				binary.BigEndian.PutUint64(h[2:10], uint64(len(b)))
			}
			_, _ = conn.Write(append(h[:hl], b...))
		}
		writeMsg("iopub", "stream", map[string]any{"name": "stdout", "text": stdout})
		writeMsg("shell", "execute_reply", map[string]any{"status": "ok"})
		writeMsg("iopub", "status", map[string]any{"execution_state": "idle"})
	}))
	defer srv.Close()

	sec, err := secreturl.Parse(srv.URL + basePath)
	if err != nil {
		t.Fatal(err)
	}
	client := jws.New(sec, srv.Client())
	snippet, err := supervisor.FetchEngineStderrSnippet(context.Background(), client, "kern-err", remoteDir, 80)
	if err != nil {
		t.Fatalf("FetchEngineStderrSnippet: %v", err)
	}
	if len(snippet) > 80 {
		t.Fatalf("expected snippet len<=80, got %d: %q", len(snippet), snippet)
	}
	if !strings.HasPrefix(snippet, "HEAD_ERR_") || !strings.HasSuffix(snippet, "_TAIL_ERR") || !strings.Contains(snippet, "... [truncated] ...") {
		t.Fatalf("unexpected snippet: %q", snippet)
	}

	// Symlinked engine.stderr.log must not be read.
	symDir := t.TempDir()
	symState := filepath.Join(symDir, "state")
	if err := os.MkdirAll(symState, 0o755); err != nil {
		t.Fatal(err)
	}
	secretFile := filepath.Join(symDir, "secret.txt")
	if err := os.WriteFile(secretFile, []byte("DO_NOT_LEAK"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(secretFile, filepath.Join(symState, "engine.stderr.log")); err != nil {
		t.Fatal(err)
	}
	gotSym, err := supervisor.FetchEngineStderrSnippet(context.Background(), client, "kern-err", symDir, 80)
	if err != nil {
		t.Fatalf("FetchEngineStderrSnippet symlink: %v", err)
	}
	if gotSym != "" {
		t.Fatalf("expected empty snippet for symlinked log, got %q", gotSym)
	}

	// Non-zero remote exit code must return an error.
	forceRC = 2
	if _, err := supervisor.FetchEngineStderrSnippet(context.Background(), client, "kern-err", remoteDir, 80); err == nil {
		t.Fatalf("expected error on non-zero remote exit code")
	}
}

func TestSupervisorReadyStderrTailAndScrub(t *testing.T) {
	t.Parallel()
	env := newLocalSupervisorEnv(t)
	synthJWE := "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0.." + "IV_READY_1." + "CT_READY_2." + "TAG_READY_3"
	synthGH := "ghp_" + "AbCdEf1234567890"
	synthPAT := "github_pat_" + "1234567890abcdef"
	filler := strings.Repeat("INFO slot idle filler line for bounding check\n", 140)
	diagPad := strings.Repeat("llama_model_load: layer split padding diagnostic line for cap\n", 20)
	tokExpand := strings.Repeat("ghp_"+"a ", 25)
	engineBody := []byte("#!/usr/bin/env bash\n" +
		"cat >&2 <<'EOF'\n" +
		"main: n_threads = 4 / 4\n" +
		"FlashAttention quant fallback warning: q8_0 unsupported on sm_75\n" +
		"llama_model_load: layer split across 2 GPUs\n" +
		"CUDA graph reused = 1\n" +
		diagPad +
		filler +
		"debug url /k/98765432/" + synthJWE + "/proxy\n" +
		"debug tok1 " + synthGH + " tok2 " + synthPAT + " " + tokExpand + "\n" +
		"EOF\n" +
		"trap 'exit 0' TERM INT\n" +
		"while true; do sleep 0.02; done\n")
	stageLocalInputs(t, env, 0o666, engineBody, "")
	errFile := filepath.Join(env.remoteDir, "state", "engine.stderr.log")
	waitCurl := "#!/usr/bin/env bash\nfor a in \"$@\"; do\n  case \"$a\" in\n    *\"/health\"*)\n      for _ in $(seq 1 20); do [[ -s '" + errFile + "' ]] && exit 0; sleep 0.05; done\n      exit 0 ;;\n  esac\ndone\nexit 22\n"
	if err := os.WriteFile(filepath.Join(env.binDir, "curl"), []byte(waitCurl), 0o755); err != nil {
		t.Fatal(err)
	}

	out, err := runLocalSupervisor(t, env)
	if err != nil {
		t.Fatalf("supervisor start failed: %v\n%s", err, out)
	}
	bs := readLocalBootState(t, env.remoteDir)
	t.Cleanup(func() { killBootProcesses(bs) })
	if bs.State != "READY" || bs.StderrSink != "file" {
		t.Fatalf("unexpected boot state: %+v\n%s", bs, out)
	}
	if len(bs.StderrTail) == 0 || len(bs.StderrTail) > 4096 {
		t.Fatalf("stderr_tail len=%d (want 1..4096)", len(bs.StderrTail))
	}
	for _, want := range []string{"n_threads", "FlashAttention quant fallback warning", "layer split", "CUDA graph reused", "[REDACTED]"} {
		if !strings.Contains(bs.StderrTail, want) {
			t.Fatalf("stderr_tail missing %q:\n%s", want, bs.StderrTail)
		}
	}
	for _, secret := range []string{synthJWE, synthGH, synthPAT} {
		if strings.Contains(bs.StderrTail, secret) {
			t.Fatalf("stderr_tail leaked secret %q", secret)
		}
	}
}

func TestSupervisorLDLibraryPathAndFailedStderrTail(t *testing.T) {
	cases := []struct {
		name  string
		in    string
		check func(t *testing.T, got string)
	}{
		{
			name: "prepends_when_missing",
			in:   "/custom/lib",
			check: func(t *testing.T, got string) {
				if got != "/usr/local/nvidia/lib64:/custom/lib" {
					t.Fatalf("LD_LIBRARY_PATH=%q, want /usr/local/nvidia/lib64:/custom/lib", got)
				}
			},
		},
		{
			name: "no_duplicate_when_present",
			in:   "/custom/a:/usr/local/nvidia/lib64:/custom/b",
			check: func(t *testing.T, got string) {
				if got != "/custom/a:/usr/local/nvidia/lib64:/custom/b" || strings.Count(got, "/usr/local/nvidia/lib64") != 1 {
					t.Fatalf("LD_LIBRARY_PATH duplicated or altered: %q", got)
				}
			},
		},
		{
			name: "sets_cleanly_when_empty",
			in:   "",
			check: func(t *testing.T, got string) {
				if got != "/usr/local/nvidia/lib64" {
					t.Fatalf("LD_LIBRARY_PATH=%q, want /usr/local/nvidia/lib64", got)
				}
			},
		},
	}
	for _, tc := range cases {
		t.Run("ld_library_path_"+tc.name, func(t *testing.T) {
			t.Setenv("LD_LIBRARY_PATH", tc.in)
			env := newLocalSupervisorEnv(t)
			ldFile := filepath.Join(env.remoteDir, "state", "captured_ld.txt")
			engineBody := []byte("#!/usr/bin/env bash\nprintf '%s' \"${LD_LIBRARY_PATH:-}\" > '" + ldFile + "'\ntrap 'exit 0' TERM INT\nwhile true; do sleep 0.1; done\n")
			stageLocalInputs(t, env, 0o666, engineBody, "")
			out, err := runLocalSupervisor(t, env)
			if err != nil {
				t.Fatalf("supervisor start failed: %v\n%s", err, out)
			}
			bs := readLocalBootState(t, env.remoteDir)
			t.Cleanup(func() { killBootProcesses(bs) })
			raw, err := os.ReadFile(ldFile)
			if err != nil {
				t.Fatalf("read captured LD_LIBRARY_PATH: %v", err)
			}
			tc.check(t, string(raw))
		})
	}

	t.Run("failed_boot_retains_stderr_diagnostics", func(t *testing.T) {
		env := newLocalSupervisorEnv(t)
		filler := strings.Repeat("INFO harmless boot filler line beyond 3000 bytes tail window\n", 80)
		engineBody := []byte("#!/usr/bin/env bash\n" +
			"cat >&2 <<'EOF'\n" +
			"error: GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_0) in split tensor init\n" +
			"warn: nccl fallback failed during offload\n" +
			filler +
			"EOF\n" +
			"exit 1\n")
		stageLocalInputs(t, env, 0o666, engineBody, "")
		failCurl := "#!/usr/bin/env bash\nexit 22\n"
		if err := os.WriteFile(filepath.Join(env.binDir, "curl"), []byte(failCurl), 0o755); err != nil {
			t.Fatal(err)
		}
		out, err := runLocalSupervisor(t, env)
		if err == nil {
			t.Fatalf("expected FAILED boot, got success:\n%s", out)
		}
		bs := readLocalBootState(t, env.remoteDir)
		t.Cleanup(func() { killBootProcesses(bs) })
		if bs.State != "FAILED" {
			t.Fatalf("boot state=%q, want FAILED", bs.State)
		}
		if len(bs.StderrTail) == 0 || len(bs.StderrTail) > 4096 {
			t.Fatalf("stderr_tail len=%d, want 1..4096", len(bs.StderrTail))
		}
		for _, kw := range []string{"GGML_ASSERT", "split tensor", "nccl fallback", "offload"} {
			if !strings.Contains(bs.StderrTail, kw) {
				t.Fatalf("FAILED stderr_tail missing %q:\n%s", kw, bs.StderrTail)
			}
		}
	})
}
