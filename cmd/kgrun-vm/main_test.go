package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestLoadJSONConfigCLI(t *testing.T) {
	t.Parallel()

	type sampleCfg struct {
		BaseURL string `json:"base_url"`
		Name    string `json:"name"`
	}

	t.Run("help_flag", func(t *testing.T) {
		for _, flag := range []string{"-h", "--help"} {
			var out, errb bytes.Buffer
			_, _, code, ok := loadJSONConfigCLI[sampleCfg]("bench-suite", "usage text\n", []string{flag}, strings.NewReader(""), &out, &errb)
			if ok || code != 0 || out.String() != "usage text\n" || errb.Len() != 0 {
				t.Fatalf("%s: ok=%v code=%d out=%q err=%q", flag, ok, code, out.String(), errb.String())
			}
		}
	})

	t.Run("trailing_flags_without_value", func(t *testing.T) {
		for _, flag := range []string{"--config", "--base-url"} {
			var out, errb bytes.Buffer
			_, _, code, ok := loadJSONConfigCLI[sampleCfg]("qualify-vm", "usage\n", []string{flag}, strings.NewReader("{}"), &out, &errb)
			if ok || code != 2 {
				t.Fatalf("%s: ok=%v code=%d, want ok=false code=2", flag, ok, code)
			}
			wantErr := "kgrun-vm qualify-vm: unknown arg \"" + flag + "\"\n"
			if errb.String() != wantErr {
				t.Fatalf("%s: stderr=%q, want %q", flag, errb.String(), wantErr)
			}
		}
	})

	t.Run("equals_flags_and_file", func(t *testing.T) {
		cfgPath := filepath.Join(t.TempDir(), "cfg.json")
		if err := os.WriteFile(cfgPath, []byte(`{"base_url":"http://from-file","name":"ok"}`), 0o600); err != nil {
			t.Fatal(err)
		}
		var out, errb bytes.Buffer
		cfg, baseURL, code, ok := loadJSONConfigCLI[sampleCfg]("bench-suite", "usage\n", []string{"--config=" + cfgPath, "--base-url=http://override"}, strings.NewReader(""), &out, &errb)
		if !ok || code != 0 || cfg.Name != "ok" || cfg.BaseURL != "http://from-file" || baseURL != "http://override" {
			t.Fatalf("got ok=%v code=%d cfg=%+v baseURL=%q err=%q", ok, code, cfg, baseURL, errb.String())
		}
	})

	t.Run("missing_config_file", func(t *testing.T) {
		var out, errb bytes.Buffer
		_, _, code, ok := loadJSONConfigCLI[sampleCfg]("bench-suite", "usage\n", []string{"--config", filepath.Join(t.TempDir(), "missing.json")}, strings.NewReader(""), &out, &errb)
		if ok || code != 2 || !strings.HasPrefix(errb.String(), "kgrun-vm bench-suite: read config: ") {
			t.Fatalf("got ok=%v code=%d err=%q", ok, code, errb.String())
		}
	})

	t.Run("invalid_json", func(t *testing.T) {
		var out, errb bytes.Buffer
		_, _, code, ok := loadJSONConfigCLI[sampleCfg]("qualify-vm", "usage\n", nil, strings.NewReader("{bad"), &out, &errb)
		if ok || code != 2 || !strings.HasPrefix(errb.String(), "kgrun-vm qualify-vm: parse config: ") {
			t.Fatalf("got ok=%v code=%d err=%q", ok, code, errb.String())
		}
	})
}

func TestKgrunVMHelpNoInternalJargon(t *testing.T) {
	t.Parallel()
	cases := [][]string{
		{"--help"},
		{"qualify-vm", "--help"},
	}
	forbidden := []string{"RLIMIT_MEMLOCK", "QualifyVMRequest", " iff "}
	for _, args := range cases {
		var out, errb bytes.Buffer
		code := run(args, &out, &errb)
		if code != 0 || errb.Len() != 0 {
			t.Fatalf("run(%v) code=%d err=%q", args, code, errb.String())
		}
		for _, term := range forbidden {
			if strings.Contains(out.String(), term) {
				t.Errorf("kgrun-vm %v help contains forbidden term %q:\n%s", args, term, out.String())
			}
		}
	}
}
