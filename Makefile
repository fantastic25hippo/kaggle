.PHONY: install install-pi-provider test

PREFIX ?= $(HOME)/.local
BIN_DIR ?= $(PREFIX)/bin
KGRUN_BIN ?= $(BIN_DIR)/kgrun

install:
	mkdir -p "$(BIN_DIR)"
	go build -o "$(KGRUN_BIN)" ./cmd/kgrun
	chmod 0755 "$(KGRUN_BIN)"
	test -x "$(KGRUN_BIN)"
	("$(KGRUN_BIN)" 2>&1 || true) | grep -q "kgrun"

install-pi-provider: install
	"$(KGRUN_BIN)" models sync-pi

test:
	go test -race ./... && go vet ./...
