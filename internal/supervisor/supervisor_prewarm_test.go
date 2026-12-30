package supervisor_test

import (
	"bytes"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/supervisor"
)

func TestPrewarmScriptGuardsAndBehavior(t *testing.T) {
	lines := strings.Split(strings.TrimRight(supervisor.PrewarmScript, "\n"), "\n")
	if len(lines) > 40 {
		t.Fatalf("PrewarmScript has %d lines (max 40)", len(lines))
	}
	for _, want := range []string{"8 << 20", "min(32,", "5 << 30", "os.pread", "mincore", "inactive_file", "memory.stat", "def work("} {
		if !strings.Contains(supervisor.PrewarmScript, want) {
			t.Fatalf("PrewarmScript missing %q", want)
		}
	}
	workerIdx := strings.Index(supervisor.PrewarmScript, "def work(")
	if !strings.Contains(supervisor.PrewarmScript[workerIdx:], "os.open(path, os.O_RDONLY)") {
		t.Fatalf("PrewarmScript must open per-worker fd inside worker function")
	}

	if py, err := exec.LookPath("python3"); err == nil {
		tmp := t.TempDir()
		pwPath := filepath.Join(tmp, "prewarm.py")
		if err := os.WriteFile(pwPath, []byte(supervisor.PrewarmScript), 0o644); err != nil {
			t.Fatal(err)
		}
		smallPath := filepath.Join(tmp, "sample.bin")
		if err := os.WriteFile(smallPath, bytes.Repeat([]byte{0x42}, 64<<10), 0o644); err != nil {
			t.Fatal(err)
		}
		multiPath := filepath.Join(tmp, "multi.bin")
		const multiSize = 9 << 20
		if f, oerr := os.Create(multiPath); oerr != nil {
			t.Fatal(oerr)
		} else {
			if terr := f.Truncate(multiSize); terr != nil {
				_ = f.Close()
				t.Fatal(terr)
			}
			_ = f.Close()
		}

		const harness = `
import ctypes, json, os, sys, threading
real_open, real_pread, real_close, real_cdll = os.open, os.pread, os.close, ctypes.CDLL
pw_path, args = sys.argv[1], sys.argv[2:]
target = os.path.realpath(args[0]) if args else ""
lock = threading.Lock()
st = {"opens": 0, "closes": 0, "pread_count": 0, "pread_bytes": 0}
tracked, pread_fds, fd_threads = set(), set(), {}
def wrap_open(p, flags, *a, **kw):
    fd = real_open(p, flags, *a, **kw)
    try: match = bool(target) and os.path.realpath(p) == target
    except Exception: match = False
    if match:
        with lock:
            st["opens"] += 1
            tracked.add(fd)
    return fd
def wrap_pread(fd, n, off):
    with lock:
        is_tr = fd in tracked
    if is_tr:
        if os.environ.get("TEST_PREAD_ERR") == "1":
            raise OSError("injected pread error")
        b = real_pread(fd, n, off)
        tid = threading.get_ident()
        with lock:
            st["pread_count"] += 1
            st["pread_bytes"] += len(b)
            pread_fds.add(fd)
            fd_threads.setdefault(fd, set()).add(tid)
        return b
    return real_pread(fd, n, off)
def wrap_close(fd):
    with lock:
        if fd in tracked:
            st["closes"] += 1
            tracked.discard(fd)
    return real_close(fd)
os.open, os.pread, os.close = wrap_open, wrap_pread, wrap_close
mc_mode = os.environ.get("TEST_MINCORE_RES")
if mc_mode in ("0", "1"):
    class _Fn:
        argtypes = None
        def __call__(self, addr, length, vec):
            vec[0] = b"\x01" if mc_mode == "1" else b"\x00"
            return 0
    class _MC:
        def __init__(self, inner): self._i, self.mincore = inner, _Fn()
        def __getattr__(self, name): return getattr(self._i, name)
    ctypes.CDLL = lambda *a, **kw: _MC(real_cdll(*a, **kw))
sys.argv = [pw_path] + args
exec(open(pw_path).read(), {"__name__": "__main__"})
st["unique_pread_fds"] = len(pread_fds)
st["pread_fds_shared"] = any(len(ts) > 1 for ts in fd_threads.values())
print(json.dumps(st))
`
		type prewarmStats struct {
			Opens          int  `json:"opens"`
			Closes         int  `json:"closes"`
			PreadCount     int  `json:"pread_count"`
			PreadBytes     int  `json:"pread_bytes"`
			UniquePreadFDs int  `json:"unique_pread_fds"`
			PreadFDsShared bool `json:"pread_fds_shared"`
		}
		runHarness := func(env []string, args ...string) prewarmStats {
			t.Helper()
			cmd := exec.Command(py, append([]string{"-c", harness, pwPath}, args...)...)
			cmd.Env = append(os.Environ(), env...)
			out, rerr := cmd.CombinedOutput()
			if rerr != nil {
				t.Fatalf("harness prewarm.py %v failed: %v\n%s", args, rerr, string(out))
			}
			var s prewarmStats
			if jerr := json.Unmarshal(bytes.TrimSpace(out), &s); jerr != nil {
				t.Fatalf("invalid harness stats %q: %v", string(out), jerr)
			}
			if s.Opens != s.Closes {
				t.Fatalf("fd leak for args=%v env=%v: opens=%d closes=%d", args, env, s.Opens, s.Closes)
			}
			return s
		}

		// Headroom skip: exits 0 and performs zero pread calls.
		if s := runHarness([]string{"KGRUN_PREWARM_HEADROOM_BYTES=999999999999999", "TEST_MINCORE_RES=0"}, smallPath); s.PreadCount != 0 {
			t.Fatalf("headroom skip expected pread_count=0, got %+v", s)
		}
		// Already-warm fast-skip: exits 0 and performs zero pread calls.
		if s := runHarness([]string{"KGRUN_PREWARM_HEADROOM_BYTES=0", "TEST_MINCORE_RES=1"}, smallPath); s.PreadCount != 0 {
			t.Fatalf("warm skip expected pread_count=0, got %+v", s)
		}
		// Cold prewarm (single chunk): reads full 64 KiB via per-worker fd.
		sSmall := runHarness([]string{"KGRUN_PREWARM_HEADROOM_BYTES=0", "TEST_MINCORE_RES=0"}, smallPath)
		if sSmall.PreadBytes != 64<<10 || sSmall.PreadCount < 1 || sSmall.UniquePreadFDs < 1 || sSmall.PreadFDsShared {
			t.Fatalf("cold single-chunk prewarm mismatch: %+v", sSmall)
		}
		// Cold prewarm (multi-chunk 9 MiB => 2 chunks): reads full file with 2 distinct per-worker fds.
		sMulti := runHarness([]string{"KGRUN_PREWARM_HEADROOM_BYTES=0", "TEST_MINCORE_RES=0"}, multiPath)
		if sMulti.PreadBytes != multiSize || sMulti.UniquePreadFDs != 2 || sMulti.PreadFDsShared {
			t.Fatalf("cold multi-chunk prewarm mismatch: %+v", sMulti)
		}
		// Fail-open on missing file, empty args, and injected os.pread exception.
		if s := runHarness(nil, filepath.Join(tmp, "does-not-exist.bin")); s.PreadCount != 0 {
			t.Fatalf("missing file expected pread_count=0, got %+v", s)
		}
		if s := runHarness(nil); s.PreadCount != 0 {
			t.Fatalf("empty args expected pread_count=0, got %+v", s)
		}
		_ = runHarness([]string{"KGRUN_PREWARM_HEADROOM_BYTES=0", "TEST_MINCORE_RES=0", "TEST_PREAD_ERR=1"}, smallPath)
	} else {
		t.Log("python3 not found; skipping direct PrewarmScript runtime checks")
	}

	t.Run("supervisor_serial_kaggle_input_vs_cache", func(t *testing.T) {
		if _, err := exec.LookPath("python3"); err != nil {
			t.Skip("python3 not available")
		}
		env := newLocalSupervisorEnv(t)
		orderFile := filepath.Join(env.remoteDir, "order.log")
		engineBody := []byte("#!/usr/bin/env bash\necho engine >> '" + orderFile + "'\ntrap 'exit 0' TERM INT\nwhile true; do sleep 0.1; done\n")
		markerPy := "open(" + strconv.Quote(orderFile) + ", 'a').write('prewarm\\n')\n"
		if err := os.WriteFile(filepath.Join(env.remoteDir, "prewarm.py"), []byte(markerPy), 0o644); err != nil {
			t.Fatal(err)
		}
		stageLocalInputs(t, env, 0o666, engineBody, "")
		out, err := runLocalSupervisor(t, env)
		if err != nil {
			t.Fatalf("supervisor kaggle_input start failed: %v\n%s", err, out)
		}
		bs := readLocalBootState(t, env.remoteDir)
		t.Cleanup(func() { killBootProcesses(bs) })
		if bs.ModelSource != "kaggle_input" || bs.TimingsMS.Prewarm < 0 {
			t.Fatalf("unexpected kaggle_input boot state: %+v", bs)
		}
		ord, err := os.ReadFile(orderFile)
		if err != nil || strings.TrimSpace(string(ord)) != "prewarm\nengine" {
			t.Fatalf("expected serial prewarm before engine, got %q (err=%v)", string(ord), err)
		}

		// Cache model source must skip prewarm.py.
		env2 := newLocalSupervisorEnv(t)
		orderFile2 := filepath.Join(env2.remoteDir, "order.log")
		engineBody2 := []byte("#!/usr/bin/env bash\necho engine >> '" + orderFile2 + "'\ntrap 'exit 0' TERM INT\nwhile true; do sleep 0.1; done\n")
		markerPy2 := "open(" + strconv.Quote(orderFile2) + ", 'a').write('prewarm\\n')\n"
		if err := os.WriteFile(filepath.Join(env2.remoteDir, "prewarm.py"), []byte(markerPy2), 0o644); err != nil {
			t.Fatal(err)
		}
		stageLocalInputs(t, env2, 0o666, engineBody2, "")
		modelData := []byte("GGUF-LOCAL-MODEL-DATA")
		if err := os.WriteFile(filepath.Join(env2.remoteDir, "cache", "models", "m.gguf"), modelData, 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.Remove(filepath.Join(env2.inputRoot, "models", "m.gguf")); err != nil {
			t.Fatal(err)
		}
		out2, err := runLocalSupervisor(t, env2)
		if err != nil {
			t.Fatalf("supervisor cache start failed: %v\n%s", err, out2)
		}
		bs2 := readLocalBootState(t, env2.remoteDir)
		t.Cleanup(func() { killBootProcesses(bs2) })
		if bs2.ModelSource != "cache" || bs2.TimingsMS.Prewarm != 0 {
			t.Fatalf("expected cache source with prewarm=0, got %+v", bs2)
		}
		ord2, err := os.ReadFile(orderFile2)
		if err != nil || strings.TrimSpace(string(ord2)) != "engine" {
			t.Fatalf("expected prewarm skipped on cache source, got %q (err=%v)", string(ord2), err)
		}
	})
}
