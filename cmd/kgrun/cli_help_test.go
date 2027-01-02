package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func runKgrunCaptured(t *testing.T, args []string) (int, string, string) {
	t.Helper()
	var outBuf, logBuf bytes.Buffer
	origStdout, origLog := cliStdout, stderrLog
	cliStdout = &outBuf
	stderrLog = newLogger(&logBuf)
	t.Cleanup(func() {
		cliStdout = origStdout
		stderrLog = origLog
	})
	code := run(args)
	return code, outBuf.String(), logBuf.String()
}

func TestKgrunTopLevelHelp(t *testing.T) {
	for _, flagArg := range []string{"-h", "--help"} {
		t.Run(flagArg, func(t *testing.T) {
			code, out, errLog := runKgrunCaptured(t, []string{"kgrun", flagArg})
			if code != 0 {
				t.Fatalf("kgrun %s exited %d, want 0 (err=%q)", flagArg, code, errLog)
			}
			if errLog != "" {
				t.Fatalf("kgrun %s emitted unexpected error log: %q", flagArg, errLog)
			}
			if !strings.Contains(out, "Usage: kgrun") {
				t.Fatalf("kgrun %s missing Usage header:\n%s", flagArg, out)
			}
			for _, cmd := range kgrunCommands() {
				if !strings.Contains(out, cmd.name) {
					t.Fatalf("kgrun %s missing command %q:\n%s", flagArg, cmd.name, out)
				}
			}
			if !strings.Contains(out, "qualify") || !strings.Contains(out, "qualification profiles or verification suites") {
				t.Fatalf("kgrun %s missing qualify summary:\n%s", flagArg, out)
			}
			if strings.Contains(out, "\n  verify ") || strings.Contains(out, "|verify") {
				t.Fatalf("kgrun %s should not list deprecated verify as a primary command:\n%s", flagArg, out)
			}
		})
	}
}

func TestKgrunSubcommandHelpAndFlagDescriptions(t *testing.T) {
	checkFlags := func(t *testing.T, name string, fs *flag.FlagSet) {
		t.Helper()
		if fs == nil {
			return
		}
		fs.VisitAll(func(f *flag.Flag) {
			if strings.TrimSpace(f.Usage) == "" {
				t.Errorf("command %q flag --%s has empty description", name, f.Name)
			}
		})
	}

	for _, cmd := range kgrunCommands() {
		t.Run(cmd.name, func(t *testing.T) {
			checkFlags(t, cmd.name, cmd.newFlagSetSafe())
			for _, helpArg := range []string{"-h", "--help"} {
				code, out, errLog := runKgrunCaptured(t, []string{"kgrun", cmd.name, helpArg})
				if code != 0 {
					t.Fatalf("kgrun %s %s exited %d, want 0 (err=%q)", cmd.name, helpArg, code, errLog)
				}
				if errLog != "" {
					t.Fatalf("kgrun %s %s emitted unexpected error log: %q", cmd.name, helpArg, errLog)
				}
				if strings.TrimSpace(out) == "" {
					t.Fatalf("kgrun %s %s wrote empty help output", cmd.name, helpArg)
				}
			}
			for _, sub := range cmd.subcommands {
				t.Run(sub.name, func(t *testing.T) {
					checkFlags(t, cmd.name+" "+sub.name, sub.newFlagSetSafe())
					for _, helpArg := range []string{"-h", "--help"} {
						code, out, errLog := runKgrunCaptured(t, []string{"kgrun", cmd.name, sub.name, helpArg})
						if code != 0 {
							t.Fatalf("kgrun %s %s %s exited %d, want 0 (err=%q)", cmd.name, sub.name, helpArg, code, errLog)
						}
						if errLog != "" {
							t.Fatalf("kgrun %s %s %s emitted unexpected error log: %q", cmd.name, sub.name, helpArg, errLog)
						}
						if strings.TrimSpace(out) == "" {
							t.Fatalf("kgrun %s %s %s wrote empty help output", cmd.name, sub.name, helpArg)
						}
					}
				})
			}
		})
	}
}

func (c cliCommand) newFlagSetSafe() *flag.FlagSet {
	if c.newFlagSet == nil {
		return nil
	}
	return c.newFlagSet()
}

func TestKgrunQualifyHelpShowsSubcommandsAndIsolatedFlags(t *testing.T) {
	code, out, errLog := runKgrunCaptured(t, []string{"kgrun", "qualify", "--help"})
	if code != 0 || errLog != "" {
		t.Fatalf("kgrun qualify --help code=%d err=%q", code, errLog)
	}
	for _, want := range []string{"Usage: kgrun qualify <profile|suite>", "profile", "suite"} {
		if !strings.Contains(out, want) {
			t.Fatalf("kgrun qualify --help missing %q:\n%s", want, out)
		}
	}

	code, profOut, errLog := runKgrunCaptured(t, []string{"kgrun", "qualify", "profile", "--help"})
	if code != 0 || errLog != "" {
		t.Fatalf("kgrun qualify profile --help code=%d err=%q", code, errLog)
	}
	for _, want := range []string{"Usage: kgrun qualify profile", "-profile", "-repeats", "-ring-mib", "-receipt-out", "-out", "-local-vm-bin", "-vm-bin"} {
		if !strings.Contains(profOut, want) {
			t.Fatalf("kgrun qualify profile --help missing %q:\n%s", want, profOut)
		}
	}
	for _, forbidden := range []string{"\n  -suite ", "\n  -engine ", "\n  -hardware ", "\n  -nsys ", "\n  -proxy-url "} {
		if strings.Contains(profOut, forbidden) {
			t.Fatalf("kgrun qualify profile --help should not contain suite flag %q:\n%s", strings.TrimSpace(forbidden), profOut)
		}
	}

	code, suiteOut, errLog := runKgrunCaptured(t, []string{"kgrun", "qualify", "suite", "--help"})
	if code != 0 || errLog != "" {
		t.Fatalf("kgrun qualify suite --help code=%d err=%q", code, errLog)
	}
	for _, want := range []string{"Usage: kgrun qualify suite", "-suite", "-engine", "-hardware", "-nsys", "-proxy-url", "-out-dir", "-out", "-remote-vm-bin", "-vm-bin"} {
		if !strings.Contains(suiteOut, want) {
			t.Fatalf("kgrun qualify suite --help missing %q:\n%s", want, suiteOut)
		}
	}
	for _, forbidden := range []string{"-profile", "-repeats", "-ring-mib", "-receipt-out", "-local-vm-bin"} {
		if strings.Contains(suiteOut, forbidden) {
			t.Fatalf("kgrun qualify suite --help should not contain profile flag %q:\n%s", forbidden, suiteOut)
		}
	}
}

func TestKgrunJSONOnlyCommandsRejectJSONFalse(t *testing.T) {
	cases := [][]string{
		{"up", "--json=false"},
		{"probe", "--json=false"},
		{"stop", "--json=false"},
		{"status", "--json=false"},
		{"verify", "--json=false"},
		{"qualify", "suite", "--json=false"},
		{"qualify", "profile", "--profile", "phase2", "--json=false"},
		{"qualify", "profile", "--profile", "phase3", "--json=false"},
	}
	for _, args := range cases {
		name := strings.Join(args, " ")
		t.Run(name, func(t *testing.T) {
			code, out, errLog := runKgrunCaptured(t, append([]string{"kgrun"}, args...))
			if code != 2 {
				t.Fatalf("kgrun %s exited %d, want 2 (out=%q err=%q)", name, code, out, errLog)
			}
			if !strings.Contains(errLog, "--json=false") {
				t.Fatalf("kgrun %s expected clear --json=false error, got %q", name, errLog)
			}
		})
	}
}

func TestKgrunUnifiedAliasFlagsRegistered(t *testing.T) {
	upFS, _ := buildUpFlagSet()
	syncFS, _ := buildModelsSyncPiFlagSet()
	profFS, _ := buildQualifyProfileFlagSet()
	suiteFS, _ := buildQualifySuiteFlagSet()
	cases := []struct {
		name string
		fs   *flag.FlagSet
		want []string
	}{
		{"up", upFS, []string{"ctx", "context-length", "install-pi", "pi-dir", "agent-dir", "configs-dir"}},
		{"models sync-pi", syncFS, []string{"ctx", "context-length", "pi-dir", "agent-dir", "configs-dir"}},
		{"qualify profile", profFS, []string{"receipt-out", "out", "local-vm-bin", "vm-bin", "configs-dir"}},
		{"qualify suite", suiteFS, []string{"out-dir", "out", "remote-vm-bin", "vm-bin", "configs-dir"}},
	}
	for _, tc := range cases {
		seen := map[string]string{}
		tc.fs.VisitAll(func(f *flag.Flag) { seen[f.Name] = f.Usage })
		for _, want := range tc.want {
			usage, ok := seen[want]
			if !ok {
				t.Errorf("%s: missing flag --%s", tc.name, want)
			} else if strings.TrimSpace(usage) == "" {
				t.Errorf("%s: flag --%s has empty description", tc.name, want)
			}
		}
		if u := seen["configs-dir"]; !strings.Contains(u, "$KGRUN_CONFIGS_DIR") {
			t.Errorf("%s: --configs-dir usage %q must mention $KGRUN_CONFIGS_DIR", tc.name, u)
		}
	}
}

func TestKgrunSecretURLRejectedBeforeHelp(t *testing.T) {
	code, out, errLog := runKgrunCaptured(t, []string{"kgrun", "--help", "https://kkb.kaggle.net/k/1/jwe/proxy"})
	if code != 2 {
		t.Fatalf("expected exit 2 when secret URL is in argv alongside --help, got %d (out=%q err=%q)", code, out, errLog)
	}
	if out != "" {
		t.Fatalf("expected no help output when secret URL is rejected, got %q", out)
	}
}

func TestKgrunQualifyMissingOrUnknownSubcommandFailsFast(t *testing.T) {
	cases := [][]string{
		{"qualify"},
		{"qualify", "--profile", "phase2"},
		{"qualify", "unknown"},
	}
	for _, args := range cases {
		name := strings.Join(args, " ")
		t.Run(name, func(t *testing.T) {
			code, out, errLog := runKgrunCaptured(t, append([]string{"kgrun"}, args...))
			if code != 2 {
				t.Fatalf("kgrun %s exited %d, want 2 (out=%q err=%q)", name, code, out, errLog)
			}
			if !strings.Contains(errLog, "kgrun qualify profile") || !strings.Contains(errLog, "kgrun qualify suite") {
				t.Fatalf("kgrun %s expected migration hint in stderr, got %q", name, errLog)
			}
		})
	}
}

func TestKgrunQualifyCrossModeFlagsRejected(t *testing.T) {
	t.Run("profile_rejects_suite_flags", func(t *testing.T) {
		suiteFlags := [][]string{
			{"--suite", "default"},
			{"--engine", "llama"},
			{"--hardware", "t4x2"},
			{"--nsys", "off"},
			{"--proxy-url", "http://127.0.0.1:18080"},
		}
		for _, fl := range suiteFlags {
			t.Run(fl[0], func(t *testing.T) {
				args := append([]string{"kgrun", "qualify", "profile", "--profile", "phase2"}, fl...)
				code, out, errLog := runKgrunCaptured(t, args)
				if code != 2 {
					t.Fatalf("expected exit 2 for %v, got %d (out=%q err=%q)", args, code, out, errLog)
				}
				if !strings.Contains(errLog, "flag provided but not defined") {
					t.Fatalf("expected explicit unknown-flag error for %v, got %q", args, errLog)
				}
			})
		}
	})

	t.Run("suite_rejects_profile_only_flags", func(t *testing.T) {
		code, out, errLog := runKgrunCaptured(t, []string{"kgrun", "qualify", "suite", "--repeats", "3"})
		if code != 2 {
			t.Fatalf("expected exit 2 for suite --repeats, got %d (out=%q err=%q)", code, out, errLog)
		}
		if !strings.Contains(errLog, "flag provided but not defined") {
			t.Fatalf("expected explicit unknown-flag error for suite --repeats, got %q", errLog)
		}
	})

	t.Run("suite_and_verify_reject_profile_flag_with_hint", func(t *testing.T) {
		cases := [][]string{
			{"qualify", "suite", "--profile", "phase2"},
			{"qualify", "suite", "-profile", "phase2"},
			{"qualify", "suite", "--profile=phase3"},
			{"qualify", "suite", "-profile=phase3"},
			{"verify", "--profile", "phase2"},
			{"verify", "-profile", "phase2"},
			{"verify", "--profile=phase3"},
			{"verify", "-profile=phase3"},
		}
		for _, args := range cases {
			name := strings.Join(args, " ")
			t.Run(name, func(t *testing.T) {
				code, out, errLog := runKgrunCaptured(t, append([]string{"kgrun"}, args...))
				if code != 2 {
					t.Fatalf("kgrun %s exited %d, want 2 (out=%q err=%q)", name, code, out, errLog)
				}
				if !strings.Contains(errLog, "kgrun qualify profile") {
					t.Fatalf("kgrun %s expected direction to kgrun qualify profile, got %q", name, errLog)
				}
			})
		}
	})
}

func TestKgrunQualifyProfileRejectsExistingDirOut(t *testing.T) {
	dir := t.TempDir()
	for _, flagName := range []string{"--out", "--receipt-out"} {
		t.Run(flagName, func(t *testing.T) {
			code, out, errLog := runKgrunCaptured(t, []string{
				"kgrun", "qualify", "profile", "--profile", "phase2", "--dry-run", flagName, dir,
			})
			if code != 2 {
				t.Fatalf("expected exit 2 for existing dir %s, got %d (out=%q err=%q)", flagName, code, out, errLog)
			}
			if !strings.Contains(errLog, "existing directory") {
				t.Fatalf("expected directory validation error, got %q", errLog)
			}
			if out != "" {
				t.Fatalf("expected no stdout output when validation fails, got %q", out)
			}
		})
	}
}

func TestKgrunDeprecatedVerifyDryRunMatchesQualifySuite(t *testing.T) {
	suiteDir := t.TempDir()
	verifyDir := t.TempDir()

	suiteCode, suiteOut, suiteErr := runKgrunCaptured(t, []string{
		"kgrun", "qualify", "suite", "--dry-run", "--out-dir", suiteDir,
	})
	if suiteCode != 0 {
		t.Fatalf("kgrun qualify suite --dry-run exited %d (out=%q err=%q)", suiteCode, suiteOut, suiteErr)
	}
	if suiteErr != "" {
		t.Fatalf("kgrun qualify suite --dry-run emitted unexpected stderr: %q", suiteErr)
	}

	verifyCode, verifyOut, verifyErr := runKgrunCaptured(t, []string{
		"kgrun", "verify", "--dry-run", "--out", verifyDir,
	})
	if verifyCode != 0 {
		t.Fatalf("kgrun verify --dry-run exited %d (out=%q err=%q)", verifyCode, verifyOut, verifyErr)
	}
	if !strings.Contains(verifyErr, "deprecated") || !strings.Contains(verifyErr, "kgrun qualify suite") {
		t.Fatalf("kgrun verify --dry-run expected deprecation warning on stderr, got %q", verifyErr)
	}

	var suiteJSON, verifyJSON map[string]any
	if err := json.Unmarshal([]byte(suiteOut), &suiteJSON); err != nil {
		t.Fatalf("kgrun qualify suite --dry-run stdout is not valid JSON: %v\n%s", err, suiteOut)
	}
	if err := json.Unmarshal([]byte(verifyOut), &verifyJSON); err != nil {
		t.Fatalf("kgrun verify --dry-run stdout is not valid JSON: %v\n%s", err, verifyOut)
	}
	// Strip timestamp/run_id fields that vary across ticks before comparing structure.
	stripDynamic := func(m map[string]any) {
		for _, k := range []string{"boot", "gpu", "workload"} {
			if sub, ok := m[k].(map[string]any); ok {
				delete(sub, "run_id")
				delete(sub, "ts_utc")
			}
		}
	}
	stripDynamic(suiteJSON)
	stripDynamic(verifyJSON)
	sb, _ := json.Marshal(suiteJSON)
	vb, _ := json.Marshal(verifyJSON)
	if string(sb) != string(vb) {
		t.Fatalf("kgrun verify --dry-run JSON mismatch vs qualify suite:\nverify=%s\nsuite =%s", vb, sb)
	}
	for _, artifact := range []string{"boot.json", "gpu.json", "workload.json"} {
		if _, err := os.Stat(filepath.Join(suiteDir, artifact)); err != nil {
			t.Fatalf("qualify suite missing artifact %s: %v", artifact, err)
		}
		if _, err := os.Stat(filepath.Join(verifyDir, artifact)); err != nil {
			t.Fatalf("verify missing artifact %s: %v", artifact, err)
		}
	}
}

func TestKgrunQualifySuiteAndVerifySecretURLGuard(t *testing.T) {
	t.Run("allows_loopback_proxy_url", func(t *testing.T) {
		for _, args := range [][]string{
			{"kgrun", "qualify", "suite", "--dry-run", "--proxy-url", "http://127.0.0.1:18080"},
			{"kgrun", "verify", "--dry-run", "--proxy-url=http://localhost:18080"},
		} {
			code, _, errLog := runKgrunCaptured(t, args)
			if code != 0 {
				t.Fatalf("%v exited %d, want 0 (err=%q)", args, code, errLog)
			}
		}
	})

	t.Run("rejects_kaggle_secret_url", func(t *testing.T) {
		secret := "https://kkb.kaggle.net/k/1/jwe/proxy"
		for _, args := range [][]string{
			{"kgrun", "qualify", "suite", "--proxy-url", secret},
			{"kgrun", "verify", "--proxy-url", secret},
			{"kgrun", "qualify", "suite", "--dry-run", secret},
			{"kgrun", "verify", "--dry-run", secret},
		} {
			code, out, _ := runKgrunCaptured(t, args)
			if code != 2 {
				t.Fatalf("%v exited %d, want 2 (out=%q)", args, code, out)
			}
			if out != "" {
				t.Fatalf("%v wrote stdout despite secret URL rejection: %q", args, out)
			}
		}
	})
}
