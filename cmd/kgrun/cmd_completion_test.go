package main

import (
	"bytes"
	"flag"
	"os/exec"
	"slices"
	"strings"
	"testing"
)

func TestKgrunCompletionValidShells(t *testing.T) {
	shells := []string{"bash", "zsh", "fish"}
	cmds := kgrunCommands()

	for _, shell := range shells {
		t.Run(shell, func(t *testing.T) {
			code, out, errLog := runKgrunCaptured(t, []string{"kgrun", "completion", shell})
			if code != 0 {
				t.Fatalf("kgrun completion %s exited %d, want 0 (err=%q)", shell, code, errLog)
			}
			if errLog != "" {
				t.Fatalf("kgrun completion %s emitted unexpected stderr: %q", shell, errLog)
			}
			if strings.TrimSpace(out) == "" {
				t.Fatalf("kgrun completion %s wrote empty output", shell)
			}

			for _, cmd := range cmds {
				if !strings.Contains(out, cmd.name) {
					t.Errorf("%s completion missing top-level command %q", shell, cmd.name)
				}
				if fs := cmd.newFlagSetSafe(); fs != nil {
					fs.VisitAll(func(f *flag.Flag) {
						want := "--" + f.Name
						if shell == "fish" {
							want = "-l " + f.Name
						}
						if !strings.Contains(out, want) {
							t.Errorf("%s completion missing flag %q for command %q", shell, want, cmd.name)
						}
					})
				}
				for _, sub := range cmd.subcommands {
					if !strings.Contains(out, sub.name) {
						t.Errorf("%s completion missing subcommand %q of %q", shell, sub.name, cmd.name)
					}
					if fs := sub.newFlagSetSafe(); fs != nil {
						fs.VisitAll(func(f *flag.Flag) {
							want := "--" + f.Name
							if shell == "fish" {
								want = "-l " + f.Name
							}
							if !strings.Contains(out, want) {
								t.Errorf("%s completion missing flag %q for subcommand %q %q", shell, want, cmd.name, sub.name)
							}
						})
					}
				}
			}

			// Verify models ls alias is emitted in all shells.
			switch shell {
			case "bash":
				if !strings.Contains(out, "list ls export-pi sync-pi") {
					t.Errorf("bash completion missing ls alias in models subcommands")
				}
				if !strings.Contains(out, "ls)\n") {
					t.Errorf("bash completion missing ls case handler")
				}
			case "zsh":
				if !strings.Contains(out, "'ls:") {
					t.Errorf("zsh completion missing ls alias description")
				}
				if !strings.Contains(out, "ls) _kgrun_models_ls ;;") {
					t.Errorf("zsh completion missing ls dispatch")
				}
			case "fish":
				if !strings.Contains(out, "-a 'ls'") {
					t.Errorf("fish completion missing ls alias entry")
				}
				if !strings.Contains(out, "__fish_seen_subcommand_from models; and __fish_seen_subcommand_from ls") {
					t.Errorf("fish completion missing ls flag condition")
				}
			}
		})
	}
}

func TestKgrunCompletionBooleanVsValueFlags(t *testing.T) {
	t.Run("zsh", func(t *testing.T) {
		code, out, errLog := runKgrunCaptured(t, []string{"kgrun", "completion", "zsh"})
		if code != 0 || errLog != "" {
			t.Fatalf("kgrun completion zsh code=%d err=%q", code, errLog)
		}
		if !strings.Contains(out, "'--force[") || strings.Contains(out, "'--force=[") {
			t.Errorf("zsh completion should treat --force as boolean flag without '='")
		}
		if !strings.Contains(out, "'--model=[") {
			t.Errorf("zsh completion should treat --model as value flag with '='")
		}
		if !strings.Contains(out, "'--include-archived[") || strings.Contains(out, "'--include-archived=[") {
			t.Errorf("zsh completion should treat --include-archived as boolean flag")
		}
		if !strings.Contains(out, "'--configs-dir=[") {
			t.Errorf("zsh completion should treat --configs-dir as value flag")
		}
	})

	t.Run("fish", func(t *testing.T) {
		code, out, errLog := runKgrunCaptured(t, []string{"kgrun", "completion", "fish"})
		if code != 0 || errLog != "" {
			t.Fatalf("kgrun completion fish code=%d err=%q", code, errLog)
		}
		if !strings.Contains(out, "-l force -d '") || strings.Contains(out, "-l force -r ") {
			t.Errorf("fish completion should treat --force as boolean flag without -r")
		}
		if !strings.Contains(out, "-l model -r -d '") {
			t.Errorf("fish completion should treat --model as value flag with -r")
		}
		if !strings.Contains(out, "-l include-archived -d '") || strings.Contains(out, "-l include-archived -r ") {
			t.Errorf("fish completion should treat --include-archived as boolean flag without -r")
		}
		if !strings.Contains(out, "-l configs-dir -r -d '") {
			t.Errorf("fish completion should treat --configs-dir as value flag with -r")
		}
	})
}

func TestKgrunCompletionInvalidArgs(t *testing.T) {
	cases := []struct {
		name    string
		args    []string
		wantErr string
	}{
		{
			name:    "missing shell",
			args:    []string{"kgrun", "completion"},
			wantErr: completionUsage,
		},
		{
			name:    "unsupported shell",
			args:    []string{"kgrun", "completion", "powershell"},
			wantErr: "unsupported shell",
		},
		{
			name:    "extra argument",
			args:    []string{"kgrun", "completion", "bash", "extra"},
			wantErr: completionUsage,
		},
		{
			name:    "unknown flag",
			args:    []string{"kgrun", "completion", "--unknown", "bash"},
			wantErr: completionUsage,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			code, out, errLog := runKgrunCaptured(t, tc.args)
			if code != 2 {
				t.Fatalf("%v exited %d, want 2 (out=%q err=%q)", tc.args, code, out, errLog)
			}
			if out != "" {
				t.Fatalf("%v wrote unexpected stdout: %q", tc.args, out)
			}
			if !strings.Contains(errLog, tc.wantErr) {
				t.Fatalf("%v expected stderr containing %q, got %q", tc.args, tc.wantErr, errLog)
			}
		})
	}
}

func TestKgrunCompletionDescriptionEscaping(t *testing.T) {
	cmds := []completionCmd{
		{
			name:    "demo",
			summary: "Run it's demo: mode [a|b]\nnext",
			flags: []completionFlag{
				{
					name:   "note",
					usage:  `owner's path: [dir\sub]`,
					isBool: false,
				},
				{
					name:   "quiet",
					usage:  "don't print: quiet",
					isBool: true,
				},
			},
		},
	}

	var zshBuf bytes.Buffer
	if err := writeZshCompletion(&zshBuf, cmds); err != nil {
		t.Fatalf("writeZshCompletion failed: %v", err)
	}
	zshOut := zshBuf.String()
	wantZshSummary := `'demo:Run it'\''s demo\: mode [a|b] next'`
	if !strings.Contains(zshOut, wantZshSummary) {
		t.Errorf("zsh summary escaping mismatch:\nwant substring: %s\ngot:\n%s", wantZshSummary, zshOut)
	}
	wantZshNote := `'--note=[owner'\''s path\: \[dir\\sub\]]:value:'`
	if !strings.Contains(zshOut, wantZshNote) {
		t.Errorf("zsh flag escaping mismatch:\nwant substring: %s\ngot:\n%s", wantZshNote, zshOut)
	}
	wantZshQuiet := `'--quiet[don'\''t print\: quiet]'`
	if !strings.Contains(zshOut, wantZshQuiet) {
		t.Errorf("zsh bool flag escaping mismatch:\nwant substring: %s\ngot:\n%s", wantZshQuiet, zshOut)
	}

	var fishBuf bytes.Buffer
	if err := writeFishCompletion(&fishBuf, cmds); err != nil {
		t.Fatalf("writeFishCompletion failed: %v", err)
	}
	fishOut := fishBuf.String()
	wantFishSummary := `-a 'demo' -d 'Run it\'s demo: mode [a|b] next'`
	if !strings.Contains(fishOut, wantFishSummary) {
		t.Errorf("fish summary escaping mismatch:\nwant substring: %s\ngot:\n%s", wantFishSummary, fishOut)
	}
	wantFishNote := `-l note -r -d 'owner\'s path: [dir\\sub]'`
	if !strings.Contains(fishOut, wantFishNote) {
		t.Errorf("fish flag escaping mismatch:\nwant substring: %s\ngot:\n%s", wantFishNote, fishOut)
	}
	wantFishQuiet := `-l quiet -d 'don\'t print: quiet'`
	if !strings.Contains(fishOut, wantFishQuiet) {
		t.Errorf("fish bool flag escaping mismatch:\nwant substring: %s\ngot:\n%s", wantFishQuiet, fishOut)
	}
}

func TestKgrunCompletionBashRuntime(t *testing.T) {
	bashPath, err := exec.LookPath("bash")
	if err != nil {
		t.Skip("bash not found in PATH")
	}

	code, script, errLog := runKgrunCaptured(t, []string{"kgrun", "completion", "bash"})
	if code != 0 || errLog != "" {
		t.Fatalf("kgrun completion bash code=%d err=%q", code, errLog)
	}

	// Verify script syntax with bash -n.
	syntaxCmd := exec.Command(bashPath, "-n")
	syntaxCmd.Stdin = strings.NewReader(script)
	if out, err := syntaxCmd.CombinedOutput(); err != nil {
		t.Fatalf("bash -n failed: %v\n%s", err, out)
	}

	runComplete := func(words []string, cword int) []string {
		t.Helper()
		var quoted []string
		for _, w := range words {
			quoted = append(quoted, "'"+strings.ReplaceAll(w, "'", `'\''`)+"'")
		}
		driver := script + "\n" +
			"COMP_WORDS=(" + strings.Join(quoted, " ") + ")\n" +
			"COMP_CWORD=" + string(rune('0'+cword)) + "\n" +
			"_kgrun_completions\n" +
			"printf '%s\\n' \"${COMPREPLY[@]}\"\n"
		cmd := exec.Command(bashPath, "-c", driver)
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("bash completion execution failed for %v: %v\n%s", words, err, out)
		}
		var replies []string
		for _, line := range strings.Split(strings.TrimSpace(string(out)), "\n") {
			if line != "" {
				replies = append(replies, line)
			}
		}
		return replies
	}

	top := runComplete([]string{"kgrun", ""}, 1)
	for _, want := range []string{"serve", "up", "models", "verify", "completion"} {
		if !slices.Contains(top, want) {
			t.Errorf("top-level bash completions missing %q: %v", want, top)
		}
	}

	modelsSubs := runComplete([]string{"kgrun", "models", ""}, 2)
	for _, want := range []string{"list", "ls", "export-pi", "sync-pi"} {
		if !slices.Contains(modelsSubs, want) {
			t.Errorf("models subcommand bash completions missing %q: %v", want, modelsSubs)
		}
	}

	lsFlags := runComplete([]string{"kgrun", "models", "ls", "--"}, 3)
	for _, want := range []string{"--configs-dir", "--engine", "--include-archived", "--json"} {
		if !slices.Contains(lsFlags, want) {
			t.Errorf("models ls bash completions missing %q: %v", want, lsFlags)
		}
	}

	compShells := runComplete([]string{"kgrun", "completion", ""}, 2)
	if !slices.Equal(compShells, []string{"bash", "zsh", "fish"}) {
		t.Errorf("completion shell choices = %v, want [bash zsh fish]", compShells)
	}

	// Non-boolean flag (--model) should leave COMPREPLY empty so bash expects a value.
	valReply := runComplete([]string{"kgrun", "up", "--model", ""}, 3)
	if len(valReply) != 0 {
		t.Errorf("expected empty COMPREPLY after value flag --model, got %v", valReply)
	}

	// Boolean flag (--force) should allow subsequent flag completions.
	boolReply := runComplete([]string{"kgrun", "up", "--force", "--"}, 3)
	if !slices.Contains(boolReply, "--model") || !slices.Contains(boolReply, "--ctx") {
		t.Errorf("expected flags after boolean flag --force, got %v", boolReply)
	}
}
