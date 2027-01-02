package supervisor_test

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

type tarEntry struct {
	body []byte
	mode int64
}

func writeTestTarGz(t *testing.T, dst string, entries map[string]tarEntry) []byte {
	t.Helper()
	var buf bytes.Buffer
	gw := gzip.NewWriter(&buf)
	tw := tar.NewWriter(gw)
	for name, ent := range entries {
		hdr := &tar.Header{
			Name: name,
			Mode: ent.mode,
			Size: int64(len(ent.body)),
		}
		if err := tw.WriteHeader(hdr); err != nil {
			t.Fatal(err)
		}
		if _, err := tw.Write(ent.body); err != nil {
			t.Fatal(err)
		}
	}
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := gw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(dst, buf.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func writeLocalPlanAndArgv(t *testing.T, env *localSupervisorEnv, planEnv string) {
	t.Helper()
	if err := os.WriteFile(filepath.Join(env.remoteDir, "plan.env"), []byte(planEnv), 0o600); err != nil {
		t.Fatal(err)
	}
	argv := "--host\n127.0.0.1\n-m\n__MODEL_PATH__\n"
	if err := os.WriteFile(filepath.Join(env.remoteDir, "argv"), []byte(argv), 0o600); err != nil {
		t.Fatal(err)
	}
}

func TestSupervisorCacheRecovery(t *testing.T) {
	engineV1 := []byte("#!/usr/bin/env bash\n# engine-v1\ntrap 'exit 0' TERM INT\nwhile true; do sleep 0.1; done\n")
	engineV2 := []byte("#!/usr/bin/env bash\n# engine-v2\ntrap 'exit 0' TERM INT\nwhile true; do sleep 0.1; done\n")
	modelData := []byte("GGUF-VALID-MODEL-BYTES")
	modelSHA := testSHA256Hex(modelData)

	t.Run("partial_model_download_cleanup", func(t *testing.T) {
		env := newLocalSupervisorEnv(t)
		stageLocalInputs(t, env, 0o755, engineV1, "")
		if err := os.Remove(filepath.Join(env.inputRoot, "models", "m.gguf")); err != nil {
			t.Fatal(err)
		}
		fakeCurl := `#!/usr/bin/env bash
out=""
url=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    -o) out="$2"; shift 2 ;;
    http*) url="$1"; shift ;;
    *) shift ;;
  esac
done
case "$url" in
  *"/health"*) exit 0 ;;
  *"m.gguf"*)
    printf 'PARTIAL-BYTES' > "$out"
    exit 18
    ;;
esac
exit 22
`
		if err := os.WriteFile(filepath.Join(env.binDir, "curl"), []byte(fakeCurl), 0o755); err != nil {
			t.Fatal(err)
		}
		writeLocalPlanAndArgv(t, env, fmt.Sprintf(`PLAN_SHA256='plan1'
HARDWARE_ID='t4x2'
ENGINE_ID='eng-a'
ENGINE_VERSION='v1'
MODEL_ID='m-a'
HEALTH_PATH='/health'
HEALTH_TIMEOUT_S='10'
ENGINE_PORT='8080'
ENGINE_BIN_NAME='llama-server'
ENGINE_INPUT_BIN='datasets/zainzulu/kgrun-engine-t4/llama-server'
ENGINE_INPUT_ARCHIVE=''
ENGINE_HF_URL=''
ENGINE_ARCHIVE_SHA256=''
ENGINE_BINARY_SHA256='%s'
MODEL_FILE_NAME='m.gguf'
MODEL_INPUT_PATH=''
MODEL_HF_URL='http://example.invalid/m.gguf'
MODEL_VERIFY_MODE='sha256'
MODEL_SHA256='%s'
MODEL_SIZE_BYTES='%d'
MODEL_MAGIC_HEX=''
`, testSHA256Hex(engineV1), modelSHA, len(modelData)))

		out, err := runLocalSupervisor(t, env)
		if err == nil {
			t.Fatalf("expected supervisor to fail on partial model download\n%s", out)
		}
		bs := readLocalBootState(t, env.remoteDir)
		if bs.State != "FAILED" || !strings.Contains(bs.Error, "model download failed") {
			t.Fatalf("unexpected boot state: %+v\n%s", bs, out)
		}
		entries, err := os.ReadDir(filepath.Join(env.remoteDir, "cache", "models"))
		if err != nil {
			t.Fatal(err)
		}
		if len(entries) != 0 {
			names := make([]string, 0, len(entries))
			for _, e := range entries {
				names = append(names, e.Name())
			}
			t.Fatalf("expected empty models cache after failed download, got %v", names)
		}
	})

	t.Run("corrupted_model_evicted_and_redownloaded", func(t *testing.T) {
		env := newLocalSupervisorEnv(t)
		stageLocalInputs(t, env, 0o755, engineV1, "")
		if err := os.Remove(filepath.Join(env.inputRoot, "models", "m.gguf")); err != nil {
			t.Fatal(err)
		}
		cachedModel := filepath.Join(env.remoteDir, "cache", "models", "m.gguf")
		if err := os.WriteFile(cachedModel, []byte("CORRUPTED-CACHE-DATA"), 0o644); err != nil {
			t.Fatal(err)
		}
		goodModelSrc := filepath.Join(env.root, "good-model.gguf")
		if err := os.WriteFile(goodModelSrc, modelData, 0o644); err != nil {
			t.Fatal(err)
		}
		fakeCurl := fmt.Sprintf(`#!/usr/bin/env bash
out=""
url=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    -o) out="$2"; shift 2 ;;
    http*) url="$1"; shift ;;
    *) shift ;;
  esac
done
case "$url" in
  *"/health"*) exit 0 ;;
  *"m.gguf"*) cp %q "$out"; exit 0 ;;
esac
exit 22
`, goodModelSrc)
		if err := os.WriteFile(filepath.Join(env.binDir, "curl"), []byte(fakeCurl), 0o755); err != nil {
			t.Fatal(err)
		}
		writeLocalPlanAndArgv(t, env, fmt.Sprintf(`PLAN_SHA256='plan1'
HARDWARE_ID='t4x2'
ENGINE_ID='eng-a'
ENGINE_VERSION='v1'
MODEL_ID='m-a'
HEALTH_PATH='/health'
HEALTH_TIMEOUT_S='10'
ENGINE_PORT='8080'
ENGINE_BIN_NAME='llama-server'
ENGINE_INPUT_BIN='datasets/zainzulu/kgrun-engine-t4/llama-server'
ENGINE_INPUT_ARCHIVE=''
ENGINE_HF_URL=''
ENGINE_ARCHIVE_SHA256=''
ENGINE_BINARY_SHA256='%s'
MODEL_FILE_NAME='m.gguf'
MODEL_INPUT_PATH=''
MODEL_HF_URL='http://example.invalid/m.gguf'
MODEL_VERIFY_MODE='sha256'
MODEL_SHA256='%s'
MODEL_SIZE_BYTES='%d'
MODEL_MAGIC_HEX=''
`, testSHA256Hex(engineV1), modelSHA, len(modelData)))

		out, err := runLocalSupervisor(t, env)
		if err != nil {
			t.Fatalf("expected corrupted cached model to self-heal: %v\n%s", err, out)
		}
		bs := readLocalBootState(t, env.remoteDir)
		t.Cleanup(func() { killBootProcesses(bs) })
		if bs.State != "READY" || bs.ModelSource != "hf" {
			t.Fatalf("expected READY with model_source=hf, got %+v", bs)
		}
		got, err := os.ReadFile(cachedModel)
		if err != nil || !bytes.Equal(got, modelData) {
			t.Fatalf("expected healed cached model bytes, got %q (err=%v)", string(got), err)
		}
		entries, err := os.ReadDir(filepath.Join(env.remoteDir, "cache", "models"))
		if err != nil {
			t.Fatal(err)
		}
		if len(entries) != 1 || entries[0].Name() != "m.gguf" {
			t.Fatalf("expected only m.gguf in models cache, got %d entries", len(entries))
		}
	})

	t.Run("corrupted_model_evicted_without_url_fails_clearly", func(t *testing.T) {
		env := newLocalSupervisorEnv(t)
		stageLocalInputs(t, env, 0o755, engineV1, "")
		if err := os.Remove(filepath.Join(env.inputRoot, "models", "m.gguf")); err != nil {
			t.Fatal(err)
		}
		cachedModel := filepath.Join(env.remoteDir, "cache", "models", "m.gguf")
		if err := os.WriteFile(cachedModel, []byte("CORRUPTED-CACHE-DATA"), 0o644); err != nil {
			t.Fatal(err)
		}
		writeLocalPlanAndArgv(t, env, fmt.Sprintf(`PLAN_SHA256='plan1'
HARDWARE_ID='t4x2'
ENGINE_ID='eng-a'
ENGINE_VERSION='v1'
MODEL_ID='m-a'
HEALTH_PATH='/health'
HEALTH_TIMEOUT_S='10'
ENGINE_PORT='8080'
ENGINE_BIN_NAME='llama-server'
ENGINE_INPUT_BIN='datasets/zainzulu/kgrun-engine-t4/llama-server'
ENGINE_INPUT_ARCHIVE=''
ENGINE_HF_URL=''
ENGINE_ARCHIVE_SHA256=''
ENGINE_BINARY_SHA256='%s'
MODEL_FILE_NAME='m.gguf'
MODEL_INPUT_PATH=''
MODEL_HF_URL=''
MODEL_VERIFY_MODE='sha256'
MODEL_SHA256='%s'
MODEL_SIZE_BYTES='%d'
MODEL_MAGIC_HEX=''
`, testSHA256Hex(engineV1), modelSHA, len(modelData)))

		out, err := runLocalSupervisor(t, env)
		if err == nil {
			t.Fatalf("expected supervisor to fail when no MODEL_HF_URL exists\n%s", out)
		}
		bs := readLocalBootState(t, env.remoteDir)
		if bs.State != "FAILED" || !strings.Contains(bs.Error, "model verification failed on cache") {
			t.Fatalf("unexpected boot state: %+v\n%s", bs, out)
		}
		if _, err := os.Stat(cachedModel); !os.IsNotExist(err) {
			t.Fatalf("expected corrupted cached model to be evicted, stat err=%v", err)
		}
	})

	t.Run("engine_version_switching_eviction_and_partial_cleanup", func(t *testing.T) {
		env := newLocalSupervisorEnv(t)
		modelPath := filepath.Join(env.inputRoot, "models", "m.gguf")
		if err := os.MkdirAll(filepath.Dir(modelPath), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(modelPath, modelData, 0o644); err != nil {
			t.Fatal(err)
		}
		arcV1 := filepath.Join(env.root, "eng-v1.tar.gz")
		arcV1Bytes := writeTestTarGz(t, arcV1, map[string]tarEntry{
			"llama-server":   {body: engineV1, mode: 0o755},
			"libggml.so.0.1": {body: []byte("SO-V1"), mode: 0o644},
		})
		arcV2 := filepath.Join(env.root, "eng-v2.tar.gz")
		arcV2Bytes := writeTestTarGz(t, arcV2, map[string]tarEntry{
			"llama-server":   {body: engineV2, mode: 0o755},
			"libggml.so.0.2": {body: []byte("SO-V2"), mode: 0o644},
		})

		fakeCurl := fmt.Sprintf(`#!/usr/bin/env bash
out=""
url=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    -o) out="$2"; shift 2 ;;
    http*) url="$1"; shift ;;
    *) shift ;;
  esac
done
case "$url" in
  *"/health"*) exit 0 ;;
  *"eng-v1.tar.gz"*) cp %q "$out"; exit 0 ;;
  *"eng-v2.tar.gz"*) cp %q "$out"; exit 0 ;;
  *"eng-fail.tar.gz"*) printf 'PARTIAL-TAR' > "$out"; exit 18 ;;
esac
exit 22
`, arcV1, arcV2)
		if err := os.WriteFile(filepath.Join(env.binDir, "curl"), []byte(fakeCurl), 0o755); err != nil {
			t.Fatal(err)
		}

		writePlan := func(ver, hfURL, arcSHA, binSHA string) {
			writeLocalPlanAndArgv(t, env, fmt.Sprintf(`PLAN_SHA256='plan-%s'
HARDWARE_ID='t4x2'
ENGINE_ID='eng-a'
ENGINE_VERSION='%s'
MODEL_ID='m-a'
HEALTH_PATH='/health'
HEALTH_TIMEOUT_S='10'
ENGINE_PORT='8080'
ENGINE_BIN_NAME='llama-server'
ENGINE_INPUT_BIN=''
ENGINE_INPUT_ARCHIVE=''
ENGINE_HF_URL='%s'
ENGINE_ARCHIVE_SHA256='%s'
ENGINE_BINARY_SHA256='%s'
MODEL_FILE_NAME='m.gguf'
MODEL_INPUT_PATH='models/m.gguf'
MODEL_HF_URL=''
MODEL_VERIFY_MODE='sha256'
MODEL_SHA256='%s'
MODEL_SIZE_BYTES='%d'
MODEL_MAGIC_HEX=''
`, ver, ver, hfURL, arcSHA, binSHA, modelSHA, len(modelData)))
		}

		// 1. Download v1/beta (exercises version key sanitization -> v1_beta).
		writePlan("v1/beta", "http://example.invalid/eng-v1.tar.gz", testSHA256Hex(arcV1Bytes), testSHA256Hex(engineV1))
		out, err := runLocalSupervisor(t, env)
		if err != nil {
			t.Fatalf("v1 boot failed: %v\n%s", err, out)
		}
		bs1 := readLocalBootState(t, env.remoteDir)
		t.Cleanup(func() { killBootProcesses(bs1) })
		if bs1.State != "READY" || bs1.EngineSource != "hf" {
			t.Fatalf("unexpected v1 boot state: %+v", bs1)
		}
		v1Dir := filepath.Join(env.remoteDir, "cache", "engine", "v1_beta")
		if _, err := os.Stat(filepath.Join(v1Dir, "libggml.so.0.1")); err != nil {
			t.Fatalf("expected co-located .so in v1_beta engine dir: %v", err)
		}

		// 2. Switch to v2 without mismatch against cached v1_beta.
		writePlan("v2", "http://example.invalid/eng-v2.tar.gz", testSHA256Hex(arcV2Bytes), testSHA256Hex(engineV2))
		out, err = runLocalSupervisor(t, env)
		if err != nil {
			t.Fatalf("v2 boot failed: %v\n%s", err, out)
		}
		bs2 := readLocalBootState(t, env.remoteDir)
		t.Cleanup(func() { killBootProcesses(bs2) })
		if bs2.State != "READY" || bs2.EngineSource != "hf" {
			t.Fatalf("unexpected v2 boot state: %+v", bs2)
		}
		v2Dir := filepath.Join(env.remoteDir, "cache", "engine", "v2")
		if _, err := os.Stat(filepath.Join(v2Dir, "libggml.so.0.2")); err != nil {
			t.Fatalf("expected co-located .so in v2 engine dir: %v", err)
		}
		if _, err := os.Stat(filepath.Join(v1Dir, "llama-server")); err != nil {
			t.Fatalf("expected v1_beta engine cache preserved: %v", err)
		}

		// 3. Corrupt cached v2 binary -> evicts and re-downloads via ENGINE_HF_URL.
		if err := os.WriteFile(filepath.Join(v2Dir, "llama-server"), []byte("#!/bin/sh\necho corrupt\n"), 0o755); err != nil {
			t.Fatal(err)
		}
		out, err = runLocalSupervisor(t, env)
		if err != nil {
			t.Fatalf("v2 self-heal boot failed: %v\n%s", err, out)
		}
		bs3 := readLocalBootState(t, env.remoteDir)
		t.Cleanup(func() { killBootProcesses(bs3) })
		if bs3.State != "READY" || bs3.EngineSource != "hf" {
			t.Fatalf("expected READY with engine_source=hf after corruption, got %+v", bs3)
		}
		gotV2, err := os.ReadFile(filepath.Join(v2Dir, "llama-server"))
		if err != nil || !bytes.Equal(gotV2, engineV2) {
			t.Fatalf("expected healed v2 engine binary, err=%v", err)
		}

		// 4. Corrupt cached v2 binary with no ENGINE_HF_URL -> evicts and fails clearly.
		if err := os.WriteFile(filepath.Join(v2Dir, "llama-server"), []byte("#!/bin/sh\necho corrupt\n"), 0o755); err != nil {
			t.Fatal(err)
		}
		writePlan("v2", "", "", testSHA256Hex(engineV2))
		out, err = runLocalSupervisor(t, env)
		if err == nil {
			t.Fatalf("expected failure when cached engine corrupted without ENGINE_HF_URL\n%s", out)
		}
		bs4 := readLocalBootState(t, env.remoteDir)
		if bs4.State != "FAILED" || !strings.Contains(bs4.Error, "cached engine sha256 mismatch") {
			t.Fatalf("unexpected boot state: %+v\n%s", bs4, out)
		}
		if _, err := os.Stat(v2Dir); !os.IsNotExist(err) {
			t.Fatalf("expected corrupted v2 engine dir evicted, stat err=%v", err)
		}

		// 5. Partial engine download failure cleans up temp files.
		writePlan("v3", "http://example.invalid/eng-fail.tar.gz", "", testSHA256Hex(engineV2))
		out, err = runLocalSupervisor(t, env)
		if err == nil {
			t.Fatalf("expected failure on partial engine download\n%s", out)
		}
		bs5 := readLocalBootState(t, env.remoteDir)
		if bs5.State != "FAILED" || !strings.Contains(bs5.Error, "engine download failed") {
			t.Fatalf("unexpected boot state: %+v\n%s", bs5, out)
		}
		engEntries, err := os.ReadDir(filepath.Join(env.remoteDir, "cache", "engine"))
		if err != nil {
			t.Fatal(err)
		}
		for _, e := range engEntries {
			if strings.HasPrefix(e.Name(), ".") || e.Name() == "v3" {
				t.Fatalf("unexpected leftover temp or partial engine entry: %s", e.Name())
			}
		}
	})
}
