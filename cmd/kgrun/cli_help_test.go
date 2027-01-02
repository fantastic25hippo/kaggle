package main

import (
	"bytes"
	"flag"
	"strings"
	"testing"
)

func runKgrunCaptured(t *testing.T, args []string) (int, string, string) {
	t.Helper()
	code, out, _, logOut := runKgrunCapturedStreams(t, args)
	return code, out, logOut
}

func runKgrunCapturedStreams(t *testing.T, args []string) (int, string, string, string) {
	t.Helper()
	var outBuf, errBuf, logBuf bytes.Buffer
	origStdout, origStderr, origLog := cliStdout, cliStderr, stderrLog
	cliStdout = &outBuf
	cliStderr = &errBuf
	stderrLog = newLogger(&logBuf)
	t.Cleanup(func() {
		cliStdout = origStdout
		cliStderr = origStderr
		stderrLog = origLog
	})
	code := run(args)
	return code, outBuf.String(), errBuf.String(), logBuf.String()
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
		{"up", "--json=false"},
		{"probe", "--json=false"},
		{"stop", "--json=false"},
		{"status", "--json=false"},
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
	for _, args := range [][]string{
		{"kgrun", "--help", "https://kkb.kaggle.net/k/1/jwe/proxy"},
		{"kgrun", "help", "https://kkb.kaggle.net/k/1/jwe/proxy"},
		{"kgrun", "version", "https://kkb.kaggle.net/k/1/jwe/proxy"},
	} {
		code, out, errOut, errLog := runKgrunCapturedStreams(t, args)
		if code != 2 {
			t.Fatalf("args=%v: expected exit 2 when secret URL is in argv, got %d (out=%q err=%q log=%q)", args, code, out, errOut, errLog)
		}
		if out != "" || errOut != "" {
			t.Fatalf("args=%v: expected no help/version output when secret URL is rejected, got out=%q err=%q", args, out, errOut)
		}
	}
}

func TestKgrunBareInvocationPrintsUsageToStderrWithoutSlogError(t *testing.T) {
	code, out, errOut, logOut := runKgrunCapturedStreams(t, []string{"kgrun"})
	if code != 2 {
		t.Fatalf("bare kgrun exited %d, want 2", code)
	}
	if out != "" {
		t.Fatalf("bare kgrun wrote unexpected stdout: %q", out)
	}
	if logOut != "" {
		t.Fatalf("bare kgrun emitted unexpected slog error: %q", logOut)
	}
	if !strings.Contains(errOut, "Usage: kgrun") {
		t.Fatalf("bare kgrun stderr missing Usage header:\n%s", errOut)
	}
	for _, cmd := range kgrunCommands() {
		if !strings.Contains(errOut, cmd.name) {
			t.Fatalf("bare kgrun stderr missing command %q:\n%s", cmd.name, errOut)
		}
	}
}

func TestKgrunBareSubcommandGroupsPrintUsageToStderr(t *testing.T) {
	t.Run("models", func(t *testing.T) {
		code, out, errOut, logOut := runKgrunCapturedStreams(t, []string{"kgrun", "models"})
		if code != 2 || out != "" || logOut != "" {
			t.Fatalf("bare kgrun models: code=%d out=%q log=%q", code, out, logOut)
		}
		for _, want := range []string{"Usage: kgrun models", "list", "export-pi", "sync-pi"} {
			if !strings.Contains(errOut, want) {
				t.Fatalf("bare kgrun models stderr missing %q:\n%s", want, errOut)
			}
		}
	})

	t.Run("agents", func(t *testing.T) {
		code, out, errOut, logOut := runKgrunCapturedStreams(t, []string{"kgrun", "agents"})
		if code != 2 || out != "" || logOut != "" {
			t.Fatalf("bare kgrun agents: code=%d out=%q log=%q", code, out, logOut)
		}
		for _, want := range []string{"Usage: kgrun agents", "sync"} {
			if !strings.Contains(errOut, want) {
				t.Fatalf("bare kgrun agents stderr missing %q:\n%s", want, errOut)
			}
		}
	})
}

func TestKgrunHelpAndVersionSubcommands(t *testing.T) {
	t.Run("help_top_level", func(t *testing.T) {
		code, out, errOut, logOut := runKgrunCapturedStreams(t, []string{"kgrun", "help"})
		if code != 0 || errOut != "" || logOut != "" {
			t.Fatalf("kgrun help: code=%d err=%q log=%q", code, errOut, logOut)
		}
		for _, want := range []string{"Usage: kgrun", "up", "models", "agents", "help", "version"} {
			if !strings.Contains(out, want) {
				t.Fatalf("kgrun help missing %q:\n%s", want, out)
			}
		}
	})

	t.Run("help_up", func(t *testing.T) {
		code, out, errOut, logOut := runKgrunCapturedStreams(t, []string{"kgrun", "help", "up"})
		if code != 0 || errOut != "" || logOut != "" {
			t.Fatalf("kgrun help up: code=%d err=%q log=%q", code, errOut, logOut)
		}
		for _, want := range []string{"Usage: kgrun up", "-from-clipboard", "-read-stdin"} {
			if !strings.Contains(out, want) {
				t.Fatalf("kgrun help up missing %q:\n%s", want, out)
			}
		}
	})

	t.Run("help_nested_subcommands", func(t *testing.T) {
		cases := []struct {
			args []string
			want string
		}{
			{[]string{"kgrun", "help", "models"}, "Usage: kgrun models"},
			{[]string{"kgrun", "help", "models", "list"}, "Usage: kgrun models list"},
			{[]string{"kgrun", "help", "models", "ls"}, "Usage: kgrun models list"},
			{[]string{"kgrun", "help", "agents"}, "Usage: kgrun agents"},
			{[]string{"kgrun", "help", "agents", "sync"}, "Usage: kgrun agents sync"},
		}
		for _, tc := range cases {
			code, out, errOut, logOut := runKgrunCapturedStreams(t, tc.args)
			if code != 0 || errOut != "" || logOut != "" || !strings.Contains(out, tc.want) {
				t.Fatalf("args=%v: code=%d out=%q err=%q log=%q", tc.args, code, out, errOut, logOut)
			}
		}
	})

	t.Run("help_unknown", func(t *testing.T) {
		code, out, _, logOut := runKgrunCapturedStreams(t, []string{"kgrun", "help", "does-not-exist"})
		if code != 2 || out != "" || !strings.Contains(logOut, "unknown command") {
			t.Fatalf("kgrun help unknown: code=%d out=%q log=%q", code, out, logOut)
		}
	})

	t.Run("version", func(t *testing.T) {
		code, out, errOut, logOut := runKgrunCapturedStreams(t, []string{"kgrun", "version"})
		if code != 0 || errOut != "" || logOut != "" {
			t.Fatalf("kgrun version: code=%d err=%q log=%q", code, errOut, logOut)
		}
		if strings.TrimSpace(out) != "kgrun "+version {
			t.Fatalf("kgrun version output=%q, want %q", strings.TrimSpace(out), "kgrun "+version)
		}
	})

	t.Run("version_rejects_extra_args", func(t *testing.T) {
		code, _, _, _ := runKgrunCapturedStreams(t, []string{"kgrun", "version", "extra"})
		if code != 2 {
			t.Fatalf("kgrun version extra exited %d, want 2", code)
		}
	})
}
