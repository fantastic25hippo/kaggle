package tests

import (
	"archive/tar"
	"compress/gzip"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestPersistBuildDatasetScript(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)
	script := filepath.Join(root, "t4x2-kaggle-engine", "scripts", "persist_build_dataset.sh")
	harness := filepath.Join(root, "t4x2-kaggle-engine", "scripts", "test_persist_build_dataset.sh")

	if out, err := exec.Command("bash", "-n", script).CombinedOutput(); err != nil {
		t.Fatalf("bash -n %s failed: %v\n%s", script, err, out)
	}
	if out, err := exec.Command("bash", harness).CombinedOutput(); err != nil {
		t.Fatalf("shell harness %s failed: %v\n%s", harness, err, out)
	}
}

type mockKaggleOpts struct {
	initStatusOut string
	initStatusRC  int
	poll1Out      string
	poll1RC       int
	pollOut       string
	pollRC        int
	filesOut      string // empty => auto CSV from staged files
	filesRC       int
	dlSHA256Sums  string // empty => copy staged SHA256SUMS.txt
	metaSeq       []string
	metaDefault   string
}

func buildMockKaggleScript(t *testing.T, opts mockKaggleOpts) (script string, metaCountFile string) {
	t.Helper()
	stateDir := t.TempDir()
	statusCount := filepath.Join(stateDir, "status-count")
	metaCountFile = filepath.Join(stateDir, "meta-count")
	stageRef := filepath.Join(stateDir, "stage-ref")
	if opts.pollOut == "" {
		opts.pollOut = "ready"
	}
	if opts.metaDefault == "" {
		opts.metaDefault = `{"isPrivate": true, "currentVersionNumber": 1}`
	}

	var metaCases strings.Builder
	for i, m := range opts.metaSeq {
		fmt.Fprintf(&metaCases, "  if [ \"$m\" -eq %d ]; then meta=%q; fi\n", i+1, m)
	}

	filesBlock := `  sz="$(stat -c %s "$STAGE_DIR_REF/test-cache-slug.tar.gz")"
  ssz="$(stat -c %s "$STAGE_DIR_REF/SHA256SUMS.txt")"
  printf 'name,size,creationDate\ntest-cache-slug.tar.gz,%s,2026-12-31\nSHA256SUMS.txt,%s,2026-12-31\n' "$sz" "$ssz"`
	if opts.filesRC != 0 {
		filesBlock = fmt.Sprintf("  printf '%%s\\n' %q >&2\n  exit %d", opts.filesOut, opts.filesRC)
	} else if opts.filesOut != "" {
		filesFixture := filepath.Join(stateDir, "files.csv")
		if err := os.WriteFile(filesFixture, []byte(opts.filesOut+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		filesBlock = fmt.Sprintf("  cat %q", filesFixture)
	}

	dlBlock := `  cp "$STAGE_DIR_REF/SHA256SUMS.txt" "$out_dir/SHA256SUMS.txt"`
	if opts.dlSHA256Sums != "" {
		shaFixture := filepath.Join(stateDir, "remote-sha256sums.txt")
		if err := os.WriteFile(shaFixture, []byte(opts.dlSHA256Sums+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		dlBlock = fmt.Sprintf("  cp %q \"$out_dir/SHA256SUMS.txt\"", shaFixture)
	}

	script = fmt.Sprintf(`#!/usr/bin/env bash
set -euo pipefail
STAGE_DIR_REF=""
if [ -f %q ]; then STAGE_DIR_REF="$(cat %q)"; fi
case "${2:-}" in
  status)
    n=0; [ -f %q ] && n="$(cat %q)"; n=$((n+1)); echo "$n" > %q
    if [ "$n" -eq 1 ]; then printf '%%s\n' %q >&2; exit %d; fi
    if [ "$n" -eq 2 ] && [ -n %q ]; then printf '%%s\n' %q; exit %d; fi
    printf '%%s\n' %q; exit %d
    ;;
  create|version)
    echo "$4" > %q; exit 0
    ;;
  files)
%s
    exit 0
    ;;
  download)
    out_dir=""; shift 2
    while [ "$#" -gt 0 ]; do
      if [ "$1" = "-p" ]; then out_dir="$2"; shift 2; else shift; fi
    done
    mkdir -p "$out_dir"
%s
    exit 0
    ;;
  metadata)
    m=0; [ -f %q ] && m="$(cat %q)"; m=$((m+1)); echo "$m" > %q
    mkdir -p "$5"
    meta=%q
%s    printf '%%s\n' "$meta" > "$5/dataset-metadata.json"
    exit 0
    ;;
esac
exit 0
`,
		stageRef, stageRef,
		statusCount, statusCount, statusCount,
		opts.initStatusOut, opts.initStatusRC,
		opts.poll1Out, opts.poll1Out, opts.poll1RC,
		opts.pollOut, opts.pollRC,
		stageRef,
		filesBlock,
		dlBlock,
		metaCountFile, metaCountFile, metaCountFile,
		opts.metaDefault, metaCases.String(),
	)
	return script, metaCountFile
}

// setupPersistTestEnv installs a mock kaggle CLI and a valid build tree
// containing bin/llama-server, build.ninja, CMakeCache.txt, and nested
// CMakeFiles/foo.dir/bar.o.
func setupPersistTestEnv(t *testing.T, kaggleScript string) (buildDir, stageDir, mockBin string) {
	t.Helper()
	tmp := t.TempDir()
	buildDir = filepath.Join(tmp, "build")
	stageDir = filepath.Join(tmp, "stage")
	mockBin = filepath.Join(tmp, "bin")
	for _, d := range []string{
		filepath.Join(buildDir, "bin"),
		filepath.Join(buildDir, "CMakeFiles", "foo.dir"),
		mockBin,
	} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	files := map[string]struct {
		body string
		mode os.FileMode
	}{
		filepath.Join(buildDir, "bin", "llama-server"):            {"#!/bin/sh\nexit 0\n", 0o755},
		filepath.Join(buildDir, "build.ninja"):                    {"ninja_required_version = 1.5\n", 0o644},
		filepath.Join(buildDir, "CMakeCache.txt"):                 {"CMAKE_BUILD_TYPE:STRING=Release\n", 0o644},
		filepath.Join(buildDir, "CMakeFiles", "foo.dir", "bar.o"): {"obj-bytes", 0o644},
		filepath.Join(mockBin, "kaggle"):                          {kaggleScript, 0o755},
	}
	for path, spec := range files {
		if err := os.WriteFile(path, []byte(spec.body), spec.mode); err != nil {
			t.Fatal(err)
		}
	}
	return buildDir, stageDir, mockBin
}

func runPersistScript(t *testing.T, buildDir, dataset, stageDir, mockBin string) (string, error) {
	t.Helper()
	return runPersistScriptAttempts(t, buildDir, dataset, stageDir, mockBin, "5")
}

func runPersistScriptAttempts(t *testing.T, buildDir, dataset, stageDir, mockBin, attempts string) (string, error) {
	t.Helper()
	script := filepath.Join(repoRoot(t), "t4x2-kaggle-engine", "scripts", "persist_build_dataset.sh")
	cmd := exec.Command("bash", script, buildDir, dataset, stageDir)
	env := append([]string{}, os.Environ()...)
	for i, kv := range env {
		if strings.HasPrefix(kv, "PATH=") {
			env[i] = "PATH=" + mockBin + ":" + strings.TrimPrefix(kv, "PATH=")
		}
	}
	env = append(env, "T4X2_VERIFY_MAX_ATTEMPTS="+attempts, "T4X2_VERIFY_POLL_SECS=0")
	cmd.Env = env
	out, err := cmd.CombinedOutput()
	return string(out), err
}

func readTarGzEntries(t *testing.T, archivePath string) []string {
	t.Helper()
	f, err := os.Open(archivePath)
	if err != nil {
		t.Fatalf("open archive %s: %v", archivePath, err)
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		t.Fatalf("gzip reader %s: %v", archivePath, err)
	}
	defer gz.Close()
	tr := tar.NewReader(gz)
	var entries []string
	for {
		hdr, err := tr.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			t.Fatalf("tar next %s: %v", archivePath, err)
		}
		entries = append(entries, hdr.Name)
	}
	return entries
}

func TestPersistBuildDatasetVerification(t *testing.T) {
	t.Parallel()
	const dataset = "owner1/test-cache-slug"

	t.Run("ready_and_files_visible_succeeds_without_duplicates", func(t *testing.T) {
		t.Parallel()
		mock, _ := buildMockKaggleScript(t, mockKaggleOpts{
			initStatusOut: "404 Client Error: Not Found",
			initStatusRC:  1,
			poll1Out:      "pending",
			pollOut:       "ready",
		})
		buildDir, stageDir, mockBin := setupPersistTestEnv(t, mock)
		out, err := runPersistScript(t, buildDir, dataset, stageDir, mockBin)
		if err != nil {
			t.Fatalf("expected success, got err=%v\nout=%s", err, out)
		}
		if !strings.Contains(out, "persist_build_dataset: done dataset="+dataset) {
			t.Fatalf("missing done line:\n%s", out)
		}
		entries := readTarGzEntries(t, filepath.Join(stageDir, "test-cache-slug.tar.gz"))
		counts := map[string]int{}
		for _, e := range entries {
			counts[e]++
		}
		for name, c := range counts {
			if c != 1 {
				t.Fatalf("duplicate tar entry %q appeared %d times", name, c)
			}
		}
		for _, req := range []string{"bin/llama-server", "build.ninja", "CMakeCache.txt", "CMakeFiles/foo.dir/bar.o"} {
			if counts[req] != 1 {
				t.Fatalf("expected %q once in archive, got %d (entries=%v)", req, counts[req], entries)
			}
		}
	})

	t.Run("missing_build_ninja_fails_before_upload", func(t *testing.T) {
		t.Parallel()
		kaggleLog := filepath.Join(t.TempDir(), "kaggle.log")
		mock := "#!/usr/bin/env bash\necho \"$*\" >> " + kaggleLog + "\nexit 0\n"
		buildDir, stageDir, mockBin := setupPersistTestEnv(t, mock)
		if err := os.Remove(filepath.Join(buildDir, "build.ninja")); err != nil {
			t.Fatal(err)
		}
		out, err := runPersistScript(t, buildDir, dataset, stageDir, mockBin)
		if err == nil {
			t.Fatalf("expected failure when build.ninja is missing, got 0\nout=%s", out)
		}
		if _, statErr := os.Stat(kaggleLog); !os.IsNotExist(statErr) {
			t.Fatalf("kaggle CLI should not have been invoked before pre-upload validation passed")
		}
		if !strings.Contains(out, "build.ninja") {
			t.Fatalf("expected build.ninja diagnostic:\n%s", out)
		}
	})

	t.Run("corrupt_archive_fails_before_upload", func(t *testing.T) {
		t.Parallel()
		kaggleLog := filepath.Join(t.TempDir(), "kaggle.log")
		mock := "#!/usr/bin/env bash\necho \"$*\" >> " + kaggleLog + "\nexit 0\n"
		buildDir, stageDir, mockBin := setupPersistTestEnv(t, mock)
		realGzip, err := exec.LookPath("gzip")
		if err != nil {
			t.Fatalf("find gzip: %v", err)
		}
		corruptGzip := "#!/usr/bin/env bash\nfor arg in \"$@\"; do\n  if [ \"$arg\" = \"-d\" ] || [ \"$arg\" = \"--decompress\" ]; then exec " + realGzip + " \"$@\"; fi\ndone\ncat >/dev/null\nprintf 'not-gzip-data'\n"
		if err := os.WriteFile(filepath.Join(mockBin, "gzip"), []byte(corruptGzip), 0o755); err != nil {
			t.Fatal(err)
		}
		out, err := runPersistScript(t, buildDir, dataset, stageDir, mockBin)
		if err == nil {
			t.Fatalf("expected failure on corrupt archive, got 0\nout=%s", out)
		}
		if _, statErr := os.Stat(kaggleLog); !os.IsNotExist(statErr) {
			t.Fatalf("kaggle CLI should not have been invoked on corrupt archive")
		}
		if !strings.Contains(out, "readability check failed") {
			t.Fatalf("expected readability check diagnostic:\n%s", out)
		}
	})

	t.Run("update_polls_past_stale_version_then_succeeds", func(t *testing.T) {
		t.Parallel()
		mock, metaCount := buildMockKaggleScript(t, mockKaggleOpts{
			initStatusOut: "ready",
			initStatusRC:  0,
			pollOut:       "ready",
			metaSeq: []string{
				`{"isPrivate": true, "currentVersionNumber": 4}`,
				`{"isPrivate": true, "currentVersionNumber": 4}`,
				`{"isPrivate": true, "currentVersionNumber": 5}`,
			},
			metaDefault: `{"isPrivate": true, "currentVersionNumber": 5}`,
		})
		buildDir, stageDir, mockBin := setupPersistTestEnv(t, mock)
		out, err := runPersistScriptAttempts(t, buildDir, dataset, stageDir, mockBin, "4")
		if err != nil {
			t.Fatalf("expected success after version bump, got err=%v\nout=%s", err, out)
		}
		if !strings.Contains(out, "persist_build_dataset: done dataset="+dataset) {
			t.Fatalf("missing done line:\n%s", out)
		}
		rawCount, err := os.ReadFile(metaCount)
		if err != nil {
			t.Fatalf("read metaCount: %v", err)
		}
		if strings.TrimSpace(string(rawCount)) != "3" {
			t.Fatalf("expected 3 metadata calls (pre=4, stale=4, bumped=5), got %s", strings.TrimSpace(string(rawCount)))
		}
	})

	failCases := []struct {
		name     string
		attempts string
		opts     mockKaggleOpts
		wantMsg  string
	}{
		{
			name:     "update_stale_version_timeout_fails_closed",
			attempts: "2",
			opts: mockKaggleOpts{
				initStatusOut: "ready",
				initStatusRC:  0,
				pollOut:       "ready",
				metaDefault:   `{"isPrivate": true, "currentVersionNumber": 4}`,
			},
			wantMsg: "stale version=4",
		},
		{
			name:     "remote_byte_size_mismatch_fails_closed",
			attempts: "5",
			opts: mockKaggleOpts{
				initStatusOut: "404 Client Error: Not Found",
				initStatusRC:  1,
				filesOut:      "name,size,creationDate\ntest-cache-slug.tar.gz,1,2026-12-31\nSHA256SUMS.txt,99,2026-12-31",
			},
			wantMsg: "remote byte-size mismatch",
		},
		{
			name:     "remote_sha256sums_mismatch_fails_closed",
			attempts: "5",
			opts: mockKaggleOpts{
				initStatusOut: "404 Client Error: Not Found",
				initStatusRC:  1,
				dlSHA256Sums:  "deadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeef  test-cache-slug.tar.gz",
			},
			wantMsg: "SHA256SUMS.txt hash mismatch",
		},
		{
			name:     "status_http_403_fails_closed",
			attempts: "5",
			opts: mockKaggleOpts{
				initStatusOut: "404 Client Error: Not Found",
				initStatusRC:  1,
				poll1Out:      "403 Client Error: Forbidden",
				poll1RC:       1,
			},
			wantMsg: "HTTP 403",
		},
		{
			name:     "status_timeout_fails_closed",
			attempts: "2",
			opts: mockKaggleOpts{
				initStatusOut: "404 Client Error: Not Found",
				initStatusRC:  1,
				pollOut:       "pending",
			},
			wantMsg: "timed out",
		},
		{
			name:     "files_http_403_fails_closed",
			attempts: "5",
			opts: mockKaggleOpts{
				initStatusOut: "404 Client Error: Not Found",
				initStatusRC:  1,
				filesOut:      "403 - Forbidden",
				filesRC:       1,
			},
			wantMsg: "HTTP 403",
		},
	}

	for _, tc := range failCases {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			mock, _ := buildMockKaggleScript(t, tc.opts)
			buildDir, stageDir, mockBin := setupPersistTestEnv(t, mock)
			out, err := runPersistScriptAttempts(t, buildDir, dataset, stageDir, mockBin, tc.attempts)
			if err == nil {
				t.Fatalf("expected failure, got 0\nout=%s", out)
			}
			if strings.Contains(out, "persist_build_dataset: done") {
				t.Fatalf("must not print done on failure:\n%s", out)
			}
			if !strings.Contains(out, tc.wantMsg) {
				t.Fatalf("expected %q diagnostic:\n%s", tc.wantMsg, out)
			}
		})
	}
}
