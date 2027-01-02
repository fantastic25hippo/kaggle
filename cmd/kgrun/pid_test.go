package main

import (
	"errors"
	"testing"
)

func TestIsKgrunPSOutput(t *testing.T) {
	cases := []struct {
		name string
		out  string
		err  error
		want bool
	}{
		{name: "full_path_kgrun", out: "/usr/local/bin/kgrun\n", want: true},
		{name: "full_path_kgrun_prefix", out: "/opt/homebrew/bin/kgrun-pr25\n", want: true},
		{name: "full_path_with_spaces", out: "/Applications/My Tools/kgrun\n", want: true},
		{name: "basename_kgrun", out: "kgrun\n", want: true},
		{name: "basename_trimmed_prefix", out: "  kgrun-dev  \n", want: true},
		{name: "basename_dash_only", out: "kgrun-\n", want: true},
		{name: "prefix_collision_no_dash", out: "/usr/local/bin/kgrunfoo\n", want: false},
		{name: "prefix_collision_underscore", out: "kgrun_test\n", want: false},
		{name: "unrelated_basename", out: "python3\n", want: false},
		{name: "unrelated_full_path", out: "/usr/bin/bash\n", want: false},
		{name: "empty_output", out: "", want: false},
		{name: "whitespace_output", out: "   \n\t ", want: false},
		{name: "command_error_overrides_matching_output", out: "/usr/local/bin/kgrun\n", err: errors.New("exit status 1"), want: false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := isKgrunPSOutput([]byte(tc.out), tc.err); got != tc.want {
				t.Errorf("isKgrunPSOutput(%q, %v) = %v, want %v", tc.out, tc.err, got, tc.want)
			}
		})
	}
}
