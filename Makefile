.PHONY: install install-pi-provider install-t3-rule test

PREFIX ?= $(HOME)/.local
BIN_DIR ?= $(PREFIX)/bin
KGRUN_BIN ?= $(BIN_DIR)/kgrun

install:
	mkdir -p "$(BIN_DIR)"
	go build -o "$(KGRUN_BIN)" ./cmd/kgrun
	chmod 0755 "$(KGRUN_BIN)"
	test -x "$(KGRUN_BIN)"
	("$(KGRUN_BIN)" 2>&1 || true) | grep -q "kgrun"

install-pi-provider:
	./scripts/install-pi-provider.sh

install-t3-rule:
	./scripts/install-t3-rule.sh

test:
	go test -race ./... && go vet ./...
