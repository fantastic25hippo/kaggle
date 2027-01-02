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

func TestKgrunStructuredCommandsSupportJSONTrueAndFalse(t *testing.T) {
	cases := []struct {
		name        string
		build       func() *flag.FlagSet
		wantDefault string
	}{
		{"up", func() *flag.FlagSet { fs, _ := buildUpFlagSet(); return fs }, "true"},
		{"probe", func() *flag.FlagSet { fs, _ := buildProbeFlagSet(); return fs }, "true"},
		{"status", func() *flag.FlagSet { fs, _ := buildStatusFlagSet(); return fs }, "true"},
		{"stop", func() *flag.FlagSet { fs, _ := buildStopFlagSet(); return fs }, "true"},
		{"verify", func() *flag.FlagSet { fs, _ := buildVerifyFlagSet(); return fs }, "true"},
		{"qualify", func() *flag.FlagSet { fs, _ := buildQualifyFlagSet(); return fs }, "true"},
		{"save-url", func() *flag.FlagSet { fs, _ := buildSaveURLFlagSet(); return fs }, "true"},
		{"models export-pi", func() *flag.FlagSet { fs, _ := buildModelsExportPiFlagSet(); return fs }, "true"},
		{"exec", func() *flag.FlagSet { fs, _ := buildExecFlagSet(); return fs }, "false"},
		{"build", func() *flag.FlagSet { fs, _ := buildBuildFlagSet(); return fs }, "false"},
		{"models list", func() *flag.FlagSet { fs, _ := buildModelsListFlagSet(); return fs }, "false"},
		{"models sync-pi", func() *flag.FlagSet { fs, _ := buildModelsSyncPiFlagSet(); return fs }, "false"},
		{"forensics", func() *flag.FlagSet { fs, _ := buildForensicsFlagSet(); return fs }, "false"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			fs := tc.build()
			fl := fs.Lookup("json")
			if fl == nil {
				t.Fatalf("%s: missing --json flag", tc.name)
			}
			if fl.DefValue != tc.wantDefault {
				t.Fatalf("%s: --json default = %q, want %q", tc.name, fl.DefValue, tc.wantDefault)
			}
			for _, arg := range []string{"--json=true", "--json=false"} {
				pfs := tc.build()
				if err := pfs.Parse([]string{arg}); err != nil {
					t.Fatalf("%s %s parse failed: %v", tc.name, arg, err)
				}
			}
		})
	}
}

func TestKgrunURLInputFlagsAndExecStdinConflict(t *testing.T) {
	connected := []struct {
		name  string
		build func() *flag.FlagSet
	}{
		{"serve", func() *flag.FlagSet { fs, _ := buildServeFlagSet(); return fs }},
		{"probe", func() *flag.FlagSet { fs, _ := buildProbeFlagSet(); return fs }},
		{"up", func() *flag.FlagSet { fs, _ := buildUpFlagSet(); return fs }},
		{"exec", func() *flag.FlagSet { fs, _ := buildExecFlagSet(); return fs }},
		{"logs", func() *flag.FlagSet { fs, _ := buildLogsFlagSet(); return fs }},
		{"status", func() *flag.FlagSet { fs, _ := buildStatusFlagSet(); return fs }},
		{"stop", func() *flag.FlagSet { fs, _ := buildStopFlagSet(); return fs }},
		{"build", func() *flag.FlagSet { fs, _ := buildBuildFlagSet(); return fs }},
		{"verify", func() *flag.FlagSet { fs, _ := buildVerifyFlagSet(); return fs }},
		{"qualify", func() *flag.FlagSet { fs, _ := buildQualifyFlagSet(); return fs }},
	}
	for _, tc := range connected {
		t.Run(tc.name, func(t *testing.T) {
			fs := tc.build()
			for _, flagName := range []string{"read-stdin", "from-clipboard"} {
				if fs.Lookup(flagName) == nil {
					t.Fatalf("%s: missing --%s flag", tc.name, flagName)
				}
			}
		})
	}

	execFS, _ := buildExecFlagSet()
	for _, flagName := range []string{"script-stdin", "stdin"} {
		if execFS.Lookup(flagName) == nil {
			t.Fatalf("exec: missing --%s flag", flagName)
		}
	}

	for _, conflictArgs := range [][]string{
		{"kgrun", "exec", "--read-stdin", "--script-stdin"},
		{"kgrun", "exec", "--read-stdin", "--stdin"},
	} {
		t.Run(strings.Join(conflictArgs[1:], "_"), func(t *testing.T) {
			code, _, errLog := runKgrunCaptured(t, conflictArgs)
			if code != 2 {
				t.Fatalf("expected exit 2 for %v, got %d (err=%q)", conflictArgs, code, errLog)
			}
			if !strings.Contains(errLog, "--read-stdin") {
				t.Fatalf("expected clear conflict message for %v, got %q", conflictArgs, errLog)
			}
		})
	}
}

func TestKgrunHelpNoInternalJargonOrRetiredScripts(t *testing.T) {
	forbidden := []string{
		"cmd_qualify",
		"ExecResult",
		"plan_sha256",
		"model cartridge",
		"verify_e2e",
		"analyze_forensics",
	}
	checkHelp := func(t *testing.T, args []string) {
		t.Helper()
		code, out, errLog := runKgrunCaptured(t, args)
		if code != 0 || errLog != "" {
			t.Fatalf("%v failed: code=%d err=%q", args, code, errLog)
		}
		for _, term := range forbidden {
			if strings.Contains(out, term) {
				t.Errorf("%v help output contains forbidden term %q:\n%s", args, term, out)
			}
		}
	}

	checkHelp(t, []string{"kgrun", "--help"})
	for _, cmd := range kgrunCommands() {
		t.Run(cmd.name, func(t *testing.T) {
			checkHelp(t, []string{"kgrun", cmd.name, "--help"})
			for _, sub := range cmd.subcommands {
				checkHelp(t, []string{"kgrun", cmd.name, sub.name, "--help"})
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
