package main

import (
	"flag"
	"fmt"
	"io"
	"strings"
)

const (
	completionUsage   = "usage: kgrun completion <bash|zsh|fish>"
	completionSummary = "Generate shell completion script for bash, zsh, or fish"
)

type boolFlag interface {
	IsBoolFlag() bool
}

type completionFlag struct {
	name   string
	usage  string
	isBool bool
}

type completionCmd struct {
	name        string
	summary     string
	flags       []completionFlag
	subcommands []completionCmd
	argValues   []string
}

func buildCompletionFlagSet() *flag.FlagSet {
	return flag.NewFlagSet("completion", flag.ContinueOnError)
}

func runCompletion(args []string) int {
	return runCompletionTo(cliStdout, args)
}

func runCompletionTo(w io.Writer, args []string) int {
	fs := buildCompletionFlagSet()
	helped, err := parseKgrunFlagsTo(w, fs, args, "kgrun completion <bash|zsh|fish>", completionSummary)
	if helped {
		return 0
	}
	if err != nil || fs.NArg() != 1 {
		return die(2, completionUsage)
	}
	shell := fs.Arg(0)
	cmds := buildCompletionSpec(kgrunCommands())
	switch shell {
	case "bash":
		err = writeBashCompletion(w, cmds)
	case "zsh":
		err = writeZshCompletion(w, cmds)
	case "fish":
		err = writeFishCompletion(w, cmds)
	default:
		return die(2, fmt.Sprintf("unsupported shell %q (%s)", shell, completionUsage))
	}
	if err != nil {
		return die(1, err)
	}
	return 0
}

func isBoolFlag(f *flag.Flag) bool {
	if f == nil || f.Value == nil {
		return false
	}
	bf, ok := f.Value.(boolFlag)
	return ok && bf.IsBoolFlag()
}

func collectCompletionFlags(newFS func() *flag.FlagSet) []completionFlag {
	if newFS == nil {
		return nil
	}
	fs := newFS()
	if fs == nil {
		return nil
	}
	var out []completionFlag
	fs.VisitAll(func(f *flag.Flag) {
		out = append(out, completionFlag{
			name:   f.Name,
			usage:  f.Usage,
			isBool: isBoolFlag(f),
		})
	})
	return out
}

func buildCompletionSpec(commands []cliCommand) []completionCmd {
	out := make([]completionCmd, 0, len(commands))
	for _, cmd := range commands {
		cc := completionCmd{
			name:    cmd.name,
			summary: cmd.summary,
			flags:   collectCompletionFlags(cmd.newFlagSet),
		}
		if cmd.name == "completion" {
			cc.argValues = []string{"bash", "zsh", "fish"}
		}
		for _, sub := range cmd.subcommands {
			subFlags := collectCompletionFlags(sub.newFlagSet)
			cc.subcommands = append(cc.subcommands, completionCmd{
				name:    sub.name,
				summary: sub.summary,
				flags:   subFlags,
			})
			if cmd.name == "models" && sub.name == "list" {
				cc.subcommands = append(cc.subcommands, completionCmd{
					name:    "ls",
					summary: "Alias for models list",
					flags:   subFlags,
				})
			}
		}
		out = append(out, cc)
	}
	return out
}

func bashFlagLists(flags []completionFlag) (allFlags, valueFlags []string) {
	allFlags = make([]string, 0, len(flags)+2)
	for _, f := range flags {
		allFlags = append(allFlags, "--"+f.name)
		if !f.isBool {
			valueFlags = append(valueFlags, "--"+f.name, "-"+f.name)
		}
	}
	allFlags = append(allFlags, "-h", "--help")
	return allFlags, valueFlags
}

func writeBashCompletion(w io.Writer, cmds []completionCmd) error {
	var b strings.Builder
	topNames := make([]string, 0, len(cmds))
	for _, c := range cmds {
		topNames = append(topNames, c.name)
	}

	b.WriteString("# bash completion for kgrun\n")
	b.WriteString("# Usage: source <(kgrun completion bash)\n\n")
	b.WriteString("_kgrun_completions() {\n")
	b.WriteString("    local cur prev cmd subcmd\n")
	b.WriteString("    COMPREPLY=()\n")
	b.WriteString("    cur=\"${COMP_WORDS[COMP_CWORD]}\"\n")
	b.WriteString("    prev=\"\"\n")
	b.WriteString("    if [[ ${COMP_CWORD} -gt 0 ]]; then\n")
	b.WriteString("        prev=\"${COMP_WORDS[COMP_CWORD-1]}\"\n")
	b.WriteString("    fi\n\n")
	b.WriteString("    if [[ ${COMP_CWORD} -eq 1 ]]; then\n")
	b.WriteString("        if [[ \"$cur\" == -* ]]; then\n")
	b.WriteString("            COMPREPLY=( $(compgen -W \"-h --help\" -- \"$cur\") )\n")
	b.WriteString("        else\n")
	fmt.Fprintf(&b, "            COMPREPLY=( $(compgen -W \"%s\" -- \"$cur\") )\n", strings.Join(topNames, " "))
	b.WriteString("        fi\n")
	b.WriteString("        return 0\n")
	b.WriteString("    fi\n\n")
	b.WriteString("    cmd=\"${COMP_WORDS[1]}\"\n")
	b.WriteString("    case \"$cmd\" in\n")

	for _, c := range cmds {
		fmt.Fprintf(&b, "        %s)\n", c.name)
		switch {
		case len(c.subcommands) > 0:
			subNames := make([]string, 0, len(c.subcommands))
			for _, sub := range c.subcommands {
				subNames = append(subNames, sub.name)
			}
			b.WriteString("            if [[ ${COMP_CWORD} -eq 2 ]]; then\n")
			b.WriteString("                if [[ \"$cur\" == -* ]]; then\n")
			b.WriteString("                    COMPREPLY=( $(compgen -W \"-h --help\" -- \"$cur\") )\n")
			b.WriteString("                else\n")
			fmt.Fprintf(&b, "                    COMPREPLY=( $(compgen -W \"%s\" -- \"$cur\") )\n", strings.Join(subNames, " "))
			b.WriteString("                fi\n")
			b.WriteString("                return 0\n")
			b.WriteString("            fi\n")
			b.WriteString("            subcmd=\"${COMP_WORDS[2]}\"\n")
			b.WriteString("            case \"$subcmd\" in\n")
			for _, sub := range c.subcommands {
				allFlags, valueFlags := bashFlagLists(sub.flags)
				fmt.Fprintf(&b, "                %s)\n", sub.name)
				if len(valueFlags) > 0 {
					fmt.Fprintf(&b, "                    case \"$prev\" in\n")
					fmt.Fprintf(&b, "                        %s)\n", strings.Join(valueFlags, "|"))
					b.WriteString("                            return 0\n")
					b.WriteString("                            ;;\n")
					b.WriteString("                    esac\n")
				}
				fmt.Fprintf(&b, "                    COMPREPLY=( $(compgen -W \"%s\" -- \"$cur\") )\n", strings.Join(allFlags, " "))
				b.WriteString("                    return 0\n")
				b.WriteString("                    ;;\n")
			}
			b.WriteString("            esac\n")
		case len(c.argValues) > 0:
			b.WriteString("            if [[ ${COMP_CWORD} -eq 2 ]]; then\n")
			b.WriteString("                if [[ \"$cur\" == -* ]]; then\n")
			b.WriteString("                    COMPREPLY=( $(compgen -W \"-h --help\" -- \"$cur\") )\n")
			b.WriteString("                else\n")
			fmt.Fprintf(&b, "                    COMPREPLY=( $(compgen -W \"%s\" -- \"$cur\") )\n", strings.Join(c.argValues, " "))
			b.WriteString("                fi\n")
			b.WriteString("                return 0\n")
			b.WriteString("            fi\n")
		default:
			allFlags, valueFlags := bashFlagLists(c.flags)
			if len(valueFlags) > 0 {
				b.WriteString("            case \"$prev\" in\n")
				fmt.Fprintf(&b, "                %s)\n", strings.Join(valueFlags, "|"))
				b.WriteString("                    return 0\n")
				b.WriteString("                    ;;\n")
				b.WriteString("            esac\n")
			}
			fmt.Fprintf(&b, "            COMPREPLY=( $(compgen -W \"%s\" -- \"$cur\") )\n", strings.Join(allFlags, " "))
			b.WriteString("            return 0\n")
		}
		b.WriteString("            ;;\n")
	}

	b.WriteString("    esac\n")
	b.WriteString("    return 0\n")
	b.WriteString("}\n\n")
	b.WriteString("complete -o default -F _kgrun_completions kgrun\n")

	_, err := io.WriteString(w, b.String())
	return err
}

func zshFuncName(parts ...string) string {
	joined := strings.Join(parts, "_")
	return "_kgrun_" + strings.ReplaceAll(joined, "-", "_")
}

func sanitizeSingleLine(s string) string {
	s = strings.ReplaceAll(s, "\r\n", " ")
	s = strings.ReplaceAll(s, "\n", " ")
	s = strings.ReplaceAll(s, "\r", " ")
	return strings.TrimSpace(s)
}

func escapeZshDescribe(s string) string {
	s = sanitizeSingleLine(s)
	s = strings.ReplaceAll(s, `\`, `\\`)
	s = strings.ReplaceAll(s, `:`, `\:`)
	s = strings.ReplaceAll(s, `'`, `'\''`)
	return s
}

func escapeZshArgDesc(s string) string {
	s = sanitizeSingleLine(s)
	s = strings.ReplaceAll(s, `\`, `\\`)
	s = strings.ReplaceAll(s, `:`, `\:`)
	s = strings.ReplaceAll(s, `[`, `\[`)
	s = strings.ReplaceAll(s, `]`, `\]`)
	s = strings.ReplaceAll(s, `'`, `'\''`)
	return s
}

func writeZshFlagFunction(b *strings.Builder, fnName string, flags []completionFlag, argSpec string) {
	fmt.Fprintf(b, "%s() {\n", fnName)
	b.WriteString("    _arguments -s \\\n")
	b.WriteString("        '(- *)'{-h,--help}'[Show help]'")
	for _, f := range flags {
		desc := escapeZshArgDesc(f.usage)
		if f.isBool {
			fmt.Fprintf(b, " \\\n        '--%s[%s]'", f.name, desc)
		} else {
			fmt.Fprintf(b, " \\\n        '--%s=[%s]:value:'", f.name, desc)
		}
	}
	if argSpec != "" {
		fmt.Fprintf(b, " \\\n        %s", argSpec)
	}
	b.WriteString("\n}\n\n")
}

func writeZshCompletion(w io.Writer, cmds []completionCmd) error {
	var b strings.Builder

	b.WriteString("#compdef kgrun\n")
	b.WriteString("# zsh completion for kgrun\n")
	b.WriteString("# Usage: source <(kgrun completion zsh)\n\n")
	b.WriteString("_kgrun() {\n")
	b.WriteString("    local curcontext=\"$curcontext\" state line\n")
	b.WriteString("    local -a commands\n")
	b.WriteString("    commands=(\n")
	for _, c := range cmds {
		fmt.Fprintf(&b, "        '%s:%s'\n", c.name, escapeZshDescribe(c.summary))
	}
	b.WriteString("    )\n\n")
	b.WriteString("    _arguments -C \\\n")
	b.WriteString("        '(- *)'{-h,--help}'[Show help]' \\\n")
	b.WriteString("        '1:command:->command' \\\n")
	b.WriteString("        '*::arg:->args'\n\n")
	b.WriteString("    case \"$state\" in\n")
	b.WriteString("        command)\n")
	b.WriteString("            _describe -t commands 'kgrun commands' commands\n")
	b.WriteString("            ;;\n")
	b.WriteString("        args)\n")
	b.WriteString("            case \"$line[1]\" in\n")
	for _, c := range cmds {
		fmt.Fprintf(&b, "                %s) %s ;;\n", c.name, zshFuncName(c.name))
	}
	b.WriteString("            esac\n")
	b.WriteString("            ;;\n")
	b.WriteString("    esac\n")
	b.WriteString("}\n\n")

	for _, c := range cmds {
		switch {
		case len(c.subcommands) > 0:
			fmt.Fprintf(&b, "%s() {\n", zshFuncName(c.name))
			b.WriteString("    local curcontext=\"$curcontext\" state line\n")
			b.WriteString("    local -a subcommands\n")
			b.WriteString("    subcommands=(\n")
			for _, sub := range c.subcommands {
				fmt.Fprintf(&b, "        '%s:%s'\n", sub.name, escapeZshDescribe(sub.summary))
			}
			b.WriteString("    )\n\n")
			b.WriteString("    _arguments -C \\\n")
			b.WriteString("        '(- *)'{-h,--help}'[Show help]' \\\n")
			b.WriteString("        '1:subcommand:->subcommand' \\\n")
			b.WriteString("        '*::arg:->args'\n\n")
			b.WriteString("    case \"$state\" in\n")
			b.WriteString("        subcommand)\n")
			fmt.Fprintf(&b, "            _describe -t subcommands 'kgrun %s subcommands' subcommands\n", c.name)
			b.WriteString("            ;;\n")
			b.WriteString("        args)\n")
			b.WriteString("            case \"$line[1]\" in\n")
			for _, sub := range c.subcommands {
				fmt.Fprintf(&b, "                %s) %s ;;\n", sub.name, zshFuncName(c.name, sub.name))
			}
			b.WriteString("            esac\n")
			b.WriteString("            ;;\n")
			b.WriteString("    esac\n")
			b.WriteString("}\n\n")
			for _, sub := range c.subcommands {
				writeZshFlagFunction(&b, zshFuncName(c.name, sub.name), sub.flags, "")
			}
		case len(c.argValues) > 0:
			argSpec := fmt.Sprintf("'1:shell:(%s)'", strings.Join(c.argValues, " "))
			writeZshFlagFunction(&b, zshFuncName(c.name), c.flags, argSpec)
		default:
			writeZshFlagFunction(&b, zshFuncName(c.name), c.flags, "")
		}
	}

	b.WriteString("if [ \"$funcstack[1]\" = \"_kgrun\" ]; then\n")
	b.WriteString("    _kgrun \"$@\"\n")
	b.WriteString("else\n")
	b.WriteString("    compdef _kgrun kgrun\n")
	b.WriteString("fi\n")

	_, err := io.WriteString(w, b.String())
	return err
}

func escapeFishSingleQuoted(s string) string {
	s = sanitizeSingleLine(s)
	s = strings.ReplaceAll(s, `\`, `\\`)
	s = strings.ReplaceAll(s, `'`, `\'`)
	return s
}

func writeFishFlags(b *strings.Builder, cond string, flags []completionFlag) {
	fmt.Fprintf(b, "complete -c kgrun -n '%s' -s h -l help -d 'Show help'\n", cond)
	for _, f := range flags {
		desc := escapeFishSingleQuoted(f.usage)
		if f.isBool {
			fmt.Fprintf(b, "complete -c kgrun -n '%s' -l %s -d '%s'\n", cond, f.name, desc)
		} else {
			fmt.Fprintf(b, "complete -c kgrun -n '%s' -l %s -r -d '%s'\n", cond, f.name, desc)
		}
	}
}

func writeFishCompletion(w io.Writer, cmds []completionCmd) error {
	var b strings.Builder

	b.WriteString("# fish completion for kgrun\n")
	b.WriteString("# Usage: kgrun completion fish | source\n\n")
	b.WriteString("complete -c kgrun -n '__fish_use_subcommand' -s h -l help -d 'Show help'\n")
	for _, c := range cmds {
		fmt.Fprintf(&b, "complete -c kgrun -f -n '__fish_use_subcommand' -a '%s' -d '%s'\n",
			c.name, escapeFishSingleQuoted(c.summary))
	}
	b.WriteString("\n")

	for _, c := range cmds {
		switch {
		case len(c.subcommands) > 0:
			subNames := make([]string, 0, len(c.subcommands))
			for _, sub := range c.subcommands {
				subNames = append(subNames, sub.name)
			}
			noSubCond := fmt.Sprintf("__fish_seen_subcommand_from %s; and not __fish_seen_subcommand_from %s",
				c.name, strings.Join(subNames, " "))
			fmt.Fprintf(&b, "complete -c kgrun -n '%s' -s h -l help -d 'Show help'\n", noSubCond)
			for _, sub := range c.subcommands {
				fmt.Fprintf(&b, "complete -c kgrun -f -n '%s' -a '%s' -d '%s'\n",
					noSubCond, sub.name, escapeFishSingleQuoted(sub.summary))
			}
			for _, sub := range c.subcommands {
				subCond := fmt.Sprintf("__fish_seen_subcommand_from %s; and __fish_seen_subcommand_from %s", c.name, sub.name)
				writeFishFlags(&b, subCond, sub.flags)
			}
			b.WriteString("\n")
		case len(c.argValues) > 0:
			noArgCond := fmt.Sprintf("__fish_seen_subcommand_from %s; and not __fish_seen_subcommand_from %s",
				c.name, strings.Join(c.argValues, " "))
			fmt.Fprintf(&b, "complete -c kgrun -n '%s' -s h -l help -d 'Show help'\n", noArgCond)
			for _, v := range c.argValues {
				fmt.Fprintf(&b, "complete -c kgrun -f -n '%s' -a '%s' -d 'Generate %s completion script'\n",
					noArgCond, v, escapeFishSingleQuoted(v))
			}
			b.WriteString("\n")
		default:
			cond := fmt.Sprintf("__fish_seen_subcommand_from %s", c.name)
			writeFishFlags(&b, cond, c.flags)
			b.WriteString("\n")
		}
	}

	_, err := io.WriteString(w, b.String())
	return err
}
