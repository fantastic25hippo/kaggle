package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

func writeSizedFile(t *testing.T, size int64) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "model.gguf")
	f, err := os.Create(p)
	if err != nil {
		t.Fatal(err)
	}
	if err := f.Truncate(size); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	return p
}

func testPrewarmConfig(t *testing.T, headroom int64) prewarmConfig {
	t.Helper()
	dir := t.TempDir()
	// Tiny cgroup max => available ~0 => headroom gate trips unless
	// headroom is set huge and size tiny. Meminfo points at a huge
	// MemAvailable so only the cgroup min() input matters.
	if err := os.WriteFile(filepath.Join(dir, "memory.max"), []byte("1024\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "memory.current"), []byte("0\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "memory.stat"), []byte("inactive_file 0\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "meminfo"), []byte("MemAvailable: 999999999 kB\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	return prewarmConfig{
		cgroupStat:    filepath.Join(dir, "memory.stat"),
		cgroupMax:     filepath.Join(dir, "memory.max"),
		cgroupCurrent: filepath.Join(dir, "memory.current"),
		meminfoPath:   filepath.Join(dir, "meminfo"),
		headroom:      headroom,
	}
}

func coldResident(path string, size int64) (int, int, error) { return 0, 16, nil }
func warmResident(path string, size int64) (int, int, error) { return 16, 16, nil }

func TestPrewarmHeadroomSkip(t *testing.T) {
	p := writeSizedFile(t, 64<<10)
	cfg := testPrewarmConfig(t, 1<<62)
	cfg.residentFn = coldResident
	sum := prewarmFile(p, cfg)
	if sum.Skipped != "headroom" {
		t.Fatalf("expected headroom skip, got %+v", sum)
	}
	if sum.PreadCalls != 0 || sum.BytesRead != 0 {
		t.Fatalf("headroom skip must do zero pread: %+v", sum)
	}
}

func TestPrewarmResidentSkip(t *testing.T) {
	p := writeSizedFile(t, 64<<10)
	cfg := testPrewarmConfig(t, 0)
	// available = min(cgroup 1024, meminfo huge) = 1024 < size+0?
	// Use headroom 0 and a small file below 1024 to pass the gate.
	p = writeSizedFile(t, 512)
	cfg.residentFn = warmResident
	sum := prewarmFile(p, cfg)
	if sum.Skipped != "resident" {
		t.Fatalf("expected resident skip, got %+v", sum)
	}
	if sum.ResidentPages != 16 || sum.SampledPages != 16 {
		t.Fatalf("residency counts wrong: %+v", sum)
	}
	if sum.PreadCalls != 0 {
		t.Fatalf("resident skip must do zero pread: %+v", sum)
	}
}

func TestPrewarmColdSingleChunk(t *testing.T) {
	p := writeSizedFile(t, 64<<10)
	cfg := testPrewarmConfig(t, 0)
	// Pass gate: raise cgroup max via meminfo-only config.
	cfg.cgroupMax = filepath.Join(t.TempDir(), "absent")
	cfg.cgroupCurrent = filepath.Join(t.TempDir(), "absent")
	cfg.residentFn = coldResident
	sum := prewarmFile(p, cfg)
	if sum.Skipped != "" {
		t.Fatalf("cold file must not skip: %+v", sum)
	}
	if sum.BytesRead != sum.Size || sum.Chunks != 1 || sum.Workers != 1 {
		t.Fatalf("single-chunk mismatch: %+v", sum)
	}
	if sum.PreadCalls < 1 || sum.DistinctWorkerFds != 1 {
		t.Fatalf("pread/fd mismatch: %+v", sum)
	}
}

func TestPrewarmColdMultiChunkSeparateFDs(t *testing.T) {
	size := int64(9) << 20
	p := writeSizedFile(t, size)
	cfg := testPrewarmConfig(t, 0)
	cfg.cgroupMax = filepath.Join(t.TempDir(), "absent")
	cfg.cgroupCurrent = filepath.Join(t.TempDir(), "absent")
	cfg.meminfoPath = filepath.Join(t.TempDir(), "absent")
	// No availability sources => gate uses 0, which with headroom 0
	// still trips for size>0. Restore a huge meminfo.
	cfg.meminfoPath = filepath.Join(t.TempDir(), "meminfo")
	if err := os.WriteFile(cfg.meminfoPath, []byte("MemAvailable: 999999999 kB\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg.residentFn = coldResident
	sum := prewarmFile(p, cfg)
	if sum.BytesRead != size {
		t.Fatalf("multi-chunk bytes_read=%d want %d (%+v)", sum.BytesRead, size, sum)
	}
	if sum.Chunks != 2 || sum.Workers != 2 || sum.DistinctWorkerFds != 2 {
		t.Fatalf("expected 2 chunks/workers/fds, got %+v", sum)
	}
}

func TestRunPrewarmJSONAndFailOpen(t *testing.T) {
	// Missing file: fail-open exit 0 with JSON error field.
	var out, errb strings.Builder
	if code := runPrewarm([]string{"/nonexistent/model.gguf"}, &out, &errb); code != 0 {
		t.Fatalf("missing file must fail open (0), got %d", code)
	}
	var sum prewarmSummary
	if err := json.Unmarshal([]byte(out.String()), &sum); err != nil {
		t.Fatalf("summary JSON invalid: %v (%q)", err, out.String())
	}
	if sum.Error == "" {
		t.Fatalf("expected error field, got %+v", sum)
	}
	if code := runPrewarm(nil, &out, &errb); code != 2 {
		t.Fatalf("no args must be usage exit 2, got %d", code)
	}
}

func configWithGate(t *testing.T, gate, headroom int64) prewarmConfig {
	t.Helper()
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "memory.max"), []byte(strconv.FormatInt(gate, 10)+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "memory.current"), []byte("0\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "memory.stat"), []byte("inactive_file 0\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "meminfo"), []byte("MemAvailable: 999999999999 kB\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	return prewarmConfig{
		cgroupStat:    filepath.Join(dir, "memory.stat"),
		cgroupMax:     filepath.Join(dir, "memory.max"),
		cgroupCurrent: filepath.Join(dir, "memory.current"),
		meminfoPath:   filepath.Join(dir, "meminfo"),
		headroom:      headroom,
	}
}

func TestPrewarmHeadroomZeroBudget(t *testing.T) {
	p := writeSizedFile(t, 64<<10)
	for _, tc := range []struct {
		name     string
		gate     int64
		headroom int64
	}{
		{"gate_below_headroom", 4 << 20, 5 << 20},
		{"gate_equal_headroom", 5 << 20, 5 << 20},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := configWithGate(t, tc.gate, tc.headroom)
			cfg.residentFn = coldResident
			sum := prewarmFile(p, cfg)
			if sum.Skipped != "headroom" {
				t.Fatalf("expected headroom skip, got %+v", sum)
			}
			if sum.BytesRead != 0 || sum.TargetBytes != 0 || sum.Partial || sum.PreadCalls != 0 {
				t.Fatalf("zero-budget skip must read zero bytes: %+v", sum)
			}
		})
	}
}

func TestPrewarmFullBudget(t *testing.T) {
	size := int64(10) << 20
	p := writeSizedFile(t, size)
	cfg := configWithGate(t, 20<<20, 5<<20)
	var sampledSize int64
	cfg.residentFn = func(path string, sz int64) (int, int, error) {
		sampledSize = sz
		return 0, 16, nil
	}
	sum := prewarmFile(p, cfg)
	if sum.Skipped != "" || sum.Partial {
		t.Fatalf("expected full non-partial prewarm, got %+v", sum)
	}
	if sum.TargetBytes != size || sum.BytesRead != size {
		t.Fatalf("target=%d bytes_read=%d want %d (%+v)", sum.TargetBytes, sum.BytesRead, size, sum)
	}
	if sampledSize != size {
		t.Fatalf("residency sampled size=%d want %d", sampledSize, size)
	}
}

func TestPrewarmPartialClamped(t *testing.T) {
	const (
		gate     = int64(28) << 20
		headroom = int64(5) << 20
		size     = int64(26) << 20
		want     = gate - headroom // 23 MiB
	)
	p := writeSizedFile(t, size)
	cfg := configWithGate(t, gate, headroom)
	var sampledSize int64
	cfg.residentFn = func(path string, sz int64) (int, int, error) {
		sampledSize = sz
		return 0, 16, nil
	}
	sum := prewarmFile(p, cfg)
	if sum.Skipped != "" {
		t.Fatalf("partial prewarm must not skip: %+v", sum)
	}
	if !sum.Partial {
		t.Fatalf("expected Partial=true, got %+v", sum)
	}
	if sum.TargetBytes != want || sum.BytesRead != want {
		t.Fatalf("target=%d bytes_read=%d want %d (%+v)", sum.TargetBytes, sum.BytesRead, want, sum)
	}
	if sampledSize != want {
		t.Fatalf("residency sampled size=%d want %d", sampledSize, want)
	}
	if sum.Chunks != 3 || sum.Workers != 3 || sum.DistinctWorkerFds != 3 {
		t.Fatalf("expected 3 chunks/workers/fds for 23 MiB, got %+v", sum)
	}
}

func TestPrewarmPartialGiBMath(t *testing.T) {
	const (
		gate     = int64(28) << 30
		headroom = int64(5) << 30
		size     = int64(26) << 30
		want     = int64(23) << 30
	)
	p := writeSizedFile(t, size)
	cfg := configWithGate(t, gate, headroom)
	var sampledSize int64
	cfg.residentFn = func(path string, sz int64) (int, int, error) {
		sampledSize = sz
		return 16, 16, nil // skip actual 23 GiB pread in unit test
	}
	sum := prewarmFile(p, cfg)
	if !sum.Partial || sum.TargetBytes != want || sampledSize != want {
		t.Fatalf("GiB clamp mismatch: partial=%v target=%d sampled=%d want=%d (%+v)",
			sum.Partial, sum.TargetBytes, sampledSize, want, sum)
	}
}

func TestRunPrewarmStatePersistence(t *testing.T) {
	statePath := filepath.Join(t.TempDir(), "state", "prewarm.json")
	t.Setenv("KGRUN_PREWARM_STATE_PATH", statePath)
	t.Setenv("KGRUN_PREWARM_HEADROOM_BYTES", "0")

	p := writeSizedFile(t, 64<<10)
	var out, errb strings.Builder
	if code := runPrewarm([]string{p}, &out, &errb); code != 0 {
		t.Fatalf("runPrewarm exit=%d want 0 (stderr=%q)", code, errb.String())
	}
	raw, err := os.ReadFile(statePath)
	if err != nil {
		t.Fatalf("read persisted state %s: %v", statePath, err)
	}
	if string(raw) != out.String() {
		t.Fatalf("persisted JSON != stdout:\nstate:  %q\nstdout: %q", string(raw), out.String())
	}
	var sum prewarmSummary
	if err := json.Unmarshal(raw, &sum); err != nil {
		t.Fatalf("unmarshal state JSON: %v (%q)", err, string(raw))
	}
	if sum.Path != p || sum.Size != 64<<10 {
		t.Fatalf("unexpected persisted summary: %+v", sum)
	}

	// Fail-open when state path cannot be created (parent is a regular file).
	blocker := filepath.Join(t.TempDir(), "not-a-dir")
	if err := os.WriteFile(blocker, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("KGRUN_PREWARM_STATE_PATH", filepath.Join(blocker, "prewarm.json"))
	out.Reset()
	errb.Reset()
	if code := runPrewarm([]string{"/nonexistent/model.gguf"}, &out, &errb); code != 0 {
		t.Fatalf("unwritable state path must still fail-open (0), got %d", code)
	}
	var errSum prewarmSummary
	if err := json.Unmarshal([]byte(out.String()), &errSum); err != nil || errSum.Error == "" {
		t.Fatalf("expected valid error JSON on stdout, got %q (err=%v)", out.String(), err)
	}
}
