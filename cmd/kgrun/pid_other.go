//go:build !linux

package main

import (
	"os/exec"
	"strconv"
)

func isKgrunPID(pid int) bool {
	if pid <= 0 {
		return false
	}
	out, err := exec.Command("ps", "-p", strconv.Itoa(pid), "-o", "comm=").Output()
	return isKgrunPSOutput(out, err)
}
