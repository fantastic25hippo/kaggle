.PHONY: install install-pi-provider test kgrun-vm lint-sh

PREFIX ?= $(HOME)/.local
BIN_DIR ?= $(PREFIX)/bin
KGRUN_BIN ?= $(BIN_DIR)/kgrun
KGRUN_VM_BIN ?= $(BIN_DIR)/kgrun-vm

install:
	mkdir -p "$(BIN_DIR)"
	go build -ldflags="-X 'github.com/fantastic25hippo/kaggle/internal/config.InstalledConfigsDir=$(CURDIR)/configs'" -o "$(KGRUN_BIN)" ./cmd/kgrun
	chmod 0755 "$(KGRUN_BIN)"
	test -x "$(KGRUN_BIN)"
	("$(KGRUN_BIN)" 2>&1 || true) | grep -q "kgrun"
	$(MAKE) kgrun-vm
	test -x "$(KGRUN_VM_BIN)"
	"$(KGRUN_VM_BIN)" version | grep -q "kgrun-vm"

kgrun-vm:
	mkdir -p "$(BIN_DIR)"
	CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -ldflags="-s -w" -o "$(KGRUN_VM_BIN)" ./cmd/kgrun-vm
	chmod 0755 "$(KGRUN_VM_BIN)"

install-pi-provider: install
	"$(KGRUN_BIN)" models sync-pi

test:
	go test -race ./... && go vet ./...

lint-sh:
	@command -v shellcheck >/dev/null 2>&1 || { echo "error: shellcheck not found in PATH (install via 'sudo apt-get install shellcheck' or 'brew install shellcheck')" >&2; exit 1; }
	@set -eu; \
	files="$$(git ls-files '*.sh' '.githooks/*')"; \
	if [ -z "$$files" ]; then echo "error: no tracked shell scripts found" >&2; exit 1; fi; \
	printf '%s\n' "$$files" | while IFS= read -r f; do \
		[ -n "$$f" ] || continue; \
		[ -f "$$f" ] || continue; \
		shebang=""; \
		IFS= read -r shebang < "$$f" || true; \
		case "$$shebang" in \
			'#!/bin/sh'|'#!/bin/sh '*|'#!/usr/bin/env sh'|'#!/usr/bin/env sh '*) sh -n "$$f" ;; \
			*) bash -n "$$f" ;; \
		esac; \
		shellcheck "$$f"; \
	done
