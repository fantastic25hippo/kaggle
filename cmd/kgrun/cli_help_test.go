package main

import (
	"bytes"
	"flag"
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

func TestKgrunQualifyHelpShowsQualifyFlags(t *testing.T) {
	code, out, errLog := runKgrunCaptured(t, []string{"kgrun", "qualify", "--help"})
	if code != 0 || errLog != "" {
		t.Fatalf("kgrun qualify --help code=%d err=%q", code, errLog)
	}
	for _, want := range []string{"Usage: kgrun qualify", "-profile", "-repeats", "-ring-mib"} {
		if !strings.Contains(out, want) {
			t.Fatalf("kgrun qualify --help missing %q:\n%s", want, out)
		}
	}
}

func TestKgrunJSONOnlyCommandsRejectJSONFalse(t *testing.T) {
	cases := [][]string{
		{"probe", "--json=false"},
		{"verify", "--json=false"},
		{"qualify", "--profile", "phase2", "--json=false"},
		{"qualify", "--profile", "phase3", "--json=false"},
		{"verify", "--profile", "phase2", "--json=false"},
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

func TestKgrunLifecycleCommandsFormatAndJSONFlags(t *testing.T) {
	flagSets := []struct {
		name string
		fs   *flag.FlagSet
	}{
		{"status", func() *flag.FlagSet { fs, _ := buildStatusFlagSet(); return fs }()},
		{"up", func() *flag.FlagSet { fs, _ := buildUpFlagSet(); return fs }()},
		{"stop", func() *flag.FlagSet { fs, _ := buildStopFlagSet(); return fs }()},
	}
	for _, tc := range flagSets {
		t.Run(tc.name+"_registers_flags", func(t *testing.T) {
			f := tc.fs.Lookup("format")
			if f == nil {
				t.Fatalf("%s missing --format flag", tc.name)
			}
			if f.DefValue != "auto" {
				t.Fatalf("%s --format default = %q, want %q", tc.name, f.DefValue, "auto")
			}
			j := tc.fs.Lookup("json")
			if j == nil {
				t.Fatalf("%s missing --json flag", tc.name)
			}
		})
	}

	// Ensure --json=false and --format=text do not fail with exit code 2 (usage error).
	t.Setenv("KAGGLE_JUPYTER_URL", "")
	t.Setenv("KGRUN_URL_FILE", "")
	t.Setenv("XDG_RUNTIME_DIR", t.TempDir())
	for _, args := range [][]string{
		{"status", "--json=false"},
		{"status", "--format=text"},
		{"up", "--json=false"},
		{"up", "--format=text"},
		{"stop", "--json=false"},
		{"stop", "--format=text"},
	} {
		name := strings.Join(args, " ")
		t.Run("accepts_"+name, func(t *testing.T) {
			code, _, errLog := runKgrunCaptured(t, append([]string{"kgrun"}, args...))
			if code == 2 {
				t.Fatalf("kgrun %s exited 2 (usage error), want non-2 (err=%q)", name, errLog)
			}
		})
	}

	// Invalid --format and conflicting --format/--json combinations must exit 2.
	for _, tc := range []struct {
		args    []string
		wantSub string
	}{
		{[]string{"status", "--format=yaml"}, "invalid --format"},
		{[]string{"up", "--format=xml"}, "invalid --format"},
		{[]string{"stop", "--format="}, "invalid --format"},
		{[]string{"status", "--json=true", "--format=text"}, "conflicting flags"},
		{[]string{"status", "--json=false", "--format=json"}, "conflicting flags"},
		{[]string{"up", "--json", "--format=text"}, "conflicting flags"},
		{[]string{"up", "--json=false", "--format=json"}, "conflicting flags"},
		{[]string{"stop", "--json=true", "--format=text"}, "conflicting flags"},
		{[]string{"stop", "--json=false", "--format=json"}, "conflicting flags"},
	} {
		name := strings.Join(tc.args, " ")
		t.Run("rejects_"+name, func(t *testing.T) {
			code, out, errLog := runKgrunCaptured(t, append([]string{"kgrun"}, tc.args...))
			if code != 2 {
				t.Fatalf("kgrun %s exited %d, want 2 (out=%q err=%q)", name, code, out, errLog)
			}
			if !strings.Contains(errLog, tc.wantSub) {
				t.Fatalf("kgrun %s stderr %q missing %q", name, errLog, tc.wantSub)
			}
		})
	}
}

func TestKgrunUnifiedAliasFlagsRegistered(t *testing.T) {
	upFS, _ := buildUpFlagSet()
	syncFS, _ := buildModelsSyncPiFlagSet()
	cases := []struct {
		name string
		fs   *flag.FlagSet
		want []string
	}{
		{"up", upFS, []string{"ctx", "context-length", "install-pi", "pi-dir", "agent-dir", "configs-dir"}},
		{"models sync-pi", syncFS, []string{"ctx", "context-length", "pi-dir", "agent-dir", "configs-dir"}},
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
