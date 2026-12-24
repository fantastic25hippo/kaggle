.PHONY: install install-pi-provider test

PREFIX ?= $(HOME)/.local
BIN_DIR ?= $(PREFIX)/bin
KGRUN_BIN ?= $(BIN_DIR)/kgrun

install:
	mkdir -p "$(BIN_DIR)"
	go build -o "$(KGRUN_BIN)" ./cmd/kgrun
	chmod 0755 "$(KGRUN_BIN)"
	test -x "$(KGRUN_BIN)"

install-pi-provider:
	./scripts/install-pi-provider.sh

test:
	go test -race ./... && go vet ./...
