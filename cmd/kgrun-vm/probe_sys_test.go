package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestProbeSysMemlockAndBenchmarks(t *testing.T) {
	root := t.TempDir()
	big := filepath.Join(root, "sub", "model.gguf")
	if err := os.MkdirAll(filepath.Dir(big), 0o755); err != nil {
		t.Fatal(err)
	}
	f, err := os.Create(big)
	if err != nil {
		t.Fatal(err)
	}
	if err := f.Truncate(16 << 20); err != nil {
		t.Fatal(err)
	}
	// Fill first bytes so reads return data.
	if _, err := f.WriteAt([]byte("hello"), 0); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	// A small file that must be ignored by findProbeTarget ordering
	// is not guaranteed; just assert the big file is found.
	if got := findProbeTarget(root); got != big {
		t.Fatalf("findProbeTarget = %q, want %q", got, big)
	}
	res := probeSys(root)
	if res.RLimitMemlockBytes < 0 {
		t.Fatalf("memlock negative: %+v", res)
	}
	if res.InputFile != big {
		t.Fatalf("input_file = %q, want %q", res.InputFile, big)
	}
	if res.InputSeqReadMiBS <= 0 || res.InputRand4KMiBS <= 0 || res.InputRand256KMiBS <= 0 {
		t.Fatalf("benchmark rates must be > 0: %+v", res)
	}
	if res.P2PMatrix == nil {
		t.Fatalf("p2p_matrix must marshal as [], got nil")
	}
	raw, err := json.Marshal(res)
	if err != nil {
		t.Fatal(err)
	}
	for _, key := range []string{`"rlimit_memlock_bytes"`, `"input_seq_read_mib_s"`, `"input_rand_4k_mib_s"`, `"input_rand_256k_mib_s"`, `"cuda_pinned_max_mib"`} {
		if !strings.Contains(string(raw), key) {
			t.Fatalf("probe JSON missing %s: %s", key, raw)
		}
	}
}

func TestProbeSysEmptyRootFailOpen(t *testing.T) {
	res := probeSys(t.TempDir())
	if res.InputFile != "" || res.InputSeqReadMiBS != 0 {
		t.Fatalf("empty root must yield zero benchmarks: %+v", res)
	}
	var out, errb strings.Builder
	if code := runProbeSys([]string{"--input-root", t.TempDir()}, &out, &errb); code != 0 {
		t.Fatalf("probe-sys must fail open (0), got %d (%s)", code, errb.String())
	}
	var res2 probeSysResult
	if err := json.Unmarshal([]byte(out.String()), &res2); err != nil {
		t.Fatalf("probe-sys JSON invalid: %v", err)
	}
}
